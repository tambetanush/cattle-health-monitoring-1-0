"""
datagen.py

Generate random DashboardSnapshot rows for your cattle dashboard DB.

Usage examples:

    # Basic: one snapshot per month Jan–Sep 2025
    python datagen.py

    # Two snapshots per month, slightly worsening health over time
    python datagen.py --snapshots-per-month 2 --base-healthy-ratio 0.9 \
        --healthy-trend -0.05 --seed 42

    # Custom herd size & vitals
    python datagen.py --base-total-cows 150 --total-cows-std 10 \
        --temp-min 37.5 --temp-max 40.5 --hr-min 55 --hr-max 90

"""

import argparse
import random
from datetime import datetime
from zoneinfo import ZoneInfo

from app import app, db  # uses your existing Flask app & db config
from models import DashboardSnapshot

# ------------- Helpers -------------


def parse_month(s: str):
    """
    Parse a YYYY-MM string into (year, month).
    Example: "2025-01" -> (2025, 1)
    """
    try:
        dt = datetime.strptime(s, "%Y-%m")
        return dt.year, dt.month
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid month format '{s}'. Use YYYY-MM (e.g. 2025-01)."
        )


def month_range(start_year: int, start_month: int, end_year: int, end_month: int):
    """
    Inclusive range of (year, month) pairs.
    """
    year, month = start_year, start_month
    while (year < end_year) or (year == end_year and month <= end_month):
        yield year, month
        month += 1
        if month > 12:
            month = 1
            year += 1


def month_label(year: int, month: int) -> str:
    """
    Label like "2025-01" for storing in JSON.
    """
    return f"{year:04d}-{month:02d}"


# ------------- Core generation logic -------------


def generate_monthly_health(
    months,
    base_total_cows: int,
    total_cows_std: float,
    base_healthy_ratio: float,
    healthy_trend: float,
    healthy_noise: float,
):
    """
    Build monthly_health JSON array.

    Shape:
    [
      {"month": "2025-01", "total": 100, "healthy": 90, "unhealthy": 10},
      ...
    ]
    """
    result = []
    num_months = len(months)

    for idx, (year, month) in enumerate(months):
        mlabel = month_label(year, month)

        # Herd size ~ Normal(base_total_cows, total_cows_std)
        total = max(
            1,
            int(random.gauss(base_total_cows, total_cows_std)),
        )

        # Healthy ratio drifts over time
        # e.g. healthy_trend = -0.05 => 5% drop from first to last month
        if num_months > 1:
            t = idx / (num_months - 1)  # 0 at start, 1 at end
        else:
            t = 0.0
        trend_component = healthy_trend * t

        # clipping ratio between 0 and 1
        healthy_ratio = base_healthy_ratio + trend_component
        healthy_ratio += random.uniform(-healthy_noise, healthy_noise)
        healthy_ratio = max(0.0, min(1.0, healthy_ratio))

        healthy = int(round(total * healthy_ratio))
        unhealthy = max(0, total - healthy)

        result.append(
            {
                "month": mlabel,
                "total": total,
                "healthy": healthy,
                "unhealthy": unhealthy,
            }
        )
    return result


def generate_monthly_activity(months, avg_activity_base: float, activity_noise: float):
    """
    Build monthly_activity JSON array.

    Shape:
    [
      {
        "month": "2025-01",
        "resting": 40.0,   # %
        "grazing": 35.0,
        "walking": 20.0,
        "other": 5.0
      },
      ...
    ]
    Percentages sum to ~100.
    """
    result = []

    for (year, month) in months:
        mlabel = month_label(year, month)

        # Start with a base "activity" level.
        base = avg_activity_base + \
            random.uniform(-activity_noise, activity_noise)

        # Split into categories in a simple, tunable way:
        # More active months might have more walking/grazing, less resting, etc.
        # We keep this simple and plausible.
        resting = max(10.0, 50.0 - base)  # inverse-ish to activity
        grazing = max(10.0, 30.0 + base * 0.5)
        walking = max(5.0, 15.0 + base * 0.4)
        other = max(0.0, 10.0 + random.uniform(-5.0, 5.0))

        # Normalize to 100%
        total = resting + grazing + walking + other
        resting = resting / total * 100.0
        grazing = grazing / total * 100.0
        walking = walking / total * 100.0
        other = 100.0 - resting - grazing - walking  # avoid rounding drift

        result.append(
            {
                "month": mlabel,
                "resting": round(resting, 1),
                "grazing": round(grazing, 1),
                "walking": round(walking, 1),
                "other": round(other, 1),
            }
        )
    return result


def generate_monthly_vitals(
    months,
    temp_min: float,
    temp_max: float,
    hr_min: float,
    hr_max: float,
    vitals_noise: float,
):
    """
    Build monthly_vitals JSON array.

    Shape:
    [
      {
        "month": "2025-01",
        "avg_temp": 38.4,
        "avg_heart_rate": 72.3
      },
      ...
    ]
    """
    result = []

    for (year, month) in months:
        mlabel = month_label(year, month)

        base_temp = random.uniform(temp_min, temp_max)
        base_hr = random.uniform(hr_min, hr_max)

        avg_temp = base_temp + random.uniform(-vitals_noise, vitals_noise)
        avg_hr = base_hr + random.uniform(-vitals_noise * 3, vitals_noise * 3)

        result.append(
            {
                "month": mlabel,
                "avg_temp": round(avg_temp, 2),
                "avg_heart_rate": round(avg_hr, 2),
            }
        )

    return result


def generate_snapshots(args):
    """
    Main generation function. Runs inside Flask app context.
    """

    # Build list of months for which we want data in the JSON fields
    months = list(
        month_range(
            args.start_year,
            args.start_month,
            args.end_year,
            args.end_month,
        )
    )

    if args.wipe_existing:
        print("❗ Wiping existing DashboardSnapshot records...")
        DashboardSnapshot.query.delete()
        db.session.commit()

    total_snapshots = 0

    for (year, month) in months:
        for i in range(args.snapshots_per_month):
            # Created_at somewhere in this month
            day = min(28, 1 + i * 3)  # simple stagger; always valid
            created_at = datetime(
                year,
                month,
                day,
                12,
                0,
                0,
                tzinfo=ZoneInfo("Asia/Kolkata"),
            )

            # Generate JSON blobs
            monthly_health = generate_monthly_health(
                months=months,
                base_total_cows=args.base_total_cows,
                total_cows_std=args.total_cows_std,
                base_healthy_ratio=args.base_healthy_ratio,
                healthy_trend=args.healthy_trend,
                healthy_noise=args.healthy_noise,
            )

            monthly_activity = generate_monthly_activity(
                months=months,
                avg_activity_base=args.avg_activity_base,
                activity_noise=args.activity_noise,
            )

            monthly_vitals = generate_monthly_vitals(
                months=months,
                temp_min=args.temp_min,
                temp_max=args.temp_max,
                hr_min=args.hr_min,
                hr_max=args.hr_max,
                vitals_noise=args.vitals_noise,
            )

            # For the scalar totals on the snapshot, we can simply use
            # the *last* month in monthly_health (or e.g. this month).
            # Here we take the last entry, assuming it's "latest".
            latest_health = monthly_health[-1]
            total_cows = latest_health["total"]
            healthy_cows = latest_health["healthy"]
            unhealthy_cows = latest_health["unhealthy"]

            snapshot = DashboardSnapshot(
                animal_type=args.animal_type,
                created_at=created_at,
                total_cows=total_cows,
                healthy_cows=healthy_cows,
                unhealthy_cows=unhealthy_cows,
                monthly_health=monthly_health,
                monthly_activity=monthly_activity,
                monthly_vitals=monthly_vitals,
            )

            db.session.add(snapshot)
            total_snapshots += 1

    db.session.commit()
    print(f"✅ Inserted {total_snapshots} DashboardSnapshot rows.")


# ------------- CLI -------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate random DashboardSnapshot data (Jan–Sep 2025 by default)."
    )

    # Time range
    parser.add_argument(
        "--start",
        type=parse_month,
        default=("2025-01"),
        help="Start month in YYYY-MM (default: 2025-01)",
    )
    parser.add_argument(
        "--end",
        type=parse_month,
        default=("2025-09"),
        help="End month in YYYY-MM (default: 2025-09)",
    )

    # Because argparse can't parse tuples directly from default strings nicely,
    # we'll unpack them after parsing. So we override defaults properly:
    # (We will fix them right after parsing.)

    parser.add_argument(
        "--snapshots-per-month",
        type=int,
        default=10,
        help="Number of snapshots per month (default: 1)",
    )

    # Herd & health parameters
    parser.add_argument(
        "--base-total-cows",
        type=int,
        default=100,
        help="Base herd size per snapshot (mean) (default: 100)",
    )
    parser.add_argument(
        "--total-cows-std",
        type=float,
        default=5.0,
        help="Std dev for herd size (default: 5.0)",
    )
    parser.add_argument(
        "--base-healthy-ratio",
        type=float,
        default=0.9,
        help="Base proportion of healthy cattle (0–1, default: 0.9)",
    )
    parser.add_argument(
        "--healthy-trend",
        type=float,
        default=0.0,
        help=(
            "Change in healthy ratio from first to last month "
            "(e.g. -0.1 = 10%% drop over the whole period, default: 0.0)"
        ),
    )
    parser.add_argument(
        "--healthy-noise",
        type=float,
        default=0.03,
        help="Random noise added to healthy ratio per month (default: 0.03)",
    )

    # Activity parameters
    parser.add_argument(
        "--avg-activity-base",
        type=float,
        default=20.0,
        help="Base activity level used to shape monthly_activity (default: 20.0)",
    )
    parser.add_argument(
        "--activity-noise",
        type=float,
        default=5.0,
        help="Noise for activity distribution (default: 5.0)",
    )

    # Vitals parameters
    parser.add_argument(
        "--temp-min",
        type=float,
        default=37.5,
        help="Minimum average temperature (°C) (default: 37.5)",
    )
    parser.add_argument(
        "--temp-max",
        type=float,
        default=40.5,
        help="Maximum average temperature (°C) (default: 40.5)",
    )
    parser.add_argument(
        "--hr-min",
        type=float,
        default=55.0,
        help="Minimum average heart rate (bpm) (default: 55.0)",
    )
    parser.add_argument(
        "--hr-max",
        type=float,
        default=90.0,
        help="Maximum average heart rate (bpm) (default: 90.0)",
    )
    parser.add_argument(
        "--vitals-noise",
        type=float,
        default=0.3,
        help="Noise applied to vitals per month (default: 0.3)",
    )

    # Misc
    parser.add_argument(
        "--animal-type",
        type=str,
        default="calf",
        help="Animal type for dashboard snapshot (cow or calf)",
    )
    parser.add_argument(
        "--wipe-existing",
        action="store_true",
        help="Delete all existing DashboardSnapshot rows before inserting new ones.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible data (default: None)",
    )

    args = parser.parse_args()

    # Fix start/end since we used parse_month
    if isinstance(args.start, str):
        args.start_year, args.start_month = parse_month(args.start)
    else:
        args.start_year, args.start_month = args.start

    if isinstance(args.end, str):
        args.end_year, args.end_month = parse_month(args.end)
    else:
        args.end_year, args.end_month = args.end

    if args.seed is not None:
        random.seed(args.seed)

    # Run inside Flask app context
    with app.app_context():
        generate_snapshots(args)


if __name__ == "__main__":
    main()
