# models.py
from datetime import datetime
from zoneinfo import ZoneInfo

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


# ===========================
# 1️⃣ RAW SENSOR DATA TABLE
# ===========================
class RawCattleData(db.Model):
    __tablename__ = "raw_cattle_data"

    id = db.Column(db.Integer, primary_key=True)

    timestamp = db.Column(db.DateTime, nullable=False)
    cow_id = db.Column(db.String(50), nullable=False)
    animal_type = db.Column(db.String(10), nullable=False, default='calf')

    temperature = db.Column(db.Float, nullable=False)
    heart_rate = db.Column(db.Float, nullable=False)

    x_acc = db.Column(db.Float)
    y_acc = db.Column(db.Float)
    z_acc = db.Column(db.Float)

    spo2 = db.Column(db.Float)
    health_condition = db.Column(db.String(50), nullable=False)

    def to_dict(self):
        return {
            "timestamp": self.timestamp.isoformat(),
            "cow_id": self.cow_id,
            "animal_type": self.animal_type,
            "temperature": self.temperature,
            "heart_rate": self.heart_rate,
            "x_acc": self.x_acc,
            "y_acc": self.y_acc,
            "z_acc": self.z_acc,
            "spo2": self.spo2,
            "health_condition": self.health_condition,
        }


# ===========================
# 2️⃣ DASHBOARD SNAPSHOT TABLE
# ===========================
class DashboardSnapshot(db.Model):
    __tablename__ = "dashboard_snapshots"

    id = db.Column(db.Integer, primary_key=True)

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(ZoneInfo("Asia/Kolkata"))
    )

    animal_type = db.Column(db.String(10), nullable=False, default='calf')

    total_cows = db.Column(db.Integer)
    healthy_cows = db.Column(db.Integer)
    unhealthy_cows = db.Column(db.Integer)

    monthly_health = db.Column(db.JSON)
    monthly_activity = db.Column(db.JSON)
    monthly_vitals = db.Column(db.JSON)

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "animal_type": self.animal_type,
            "totals": {
                "total_cows": self.total_cows,
                "healthy": self.healthy_cows,
                "unhealthy": self.unhealthy_cows
            },
            "monthly_health": self.monthly_health,
            "monthly_activity": self.monthly_activity,
            "monthly_vitals": self.monthly_vitals
        }



# ===========================
# 4️⃣ PREDICTION HISTORY TABLE
# ===========================
class PredictionHistory(db.Model):
    __tablename__ = "prediction_history"

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(
        db.DateTime,
        default=lambda: datetime.now(ZoneInfo("Asia/Kolkata"))
    )
    animal_type = db.Column(db.String(10), nullable=False)
    predicted_disease = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    video_names = db.Column(db.String(500))

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "animal_type": self.animal_type,
            "predicted_disease": self.predicted_disease,
            "confidence": self.confidence,
            "video_names": self.video_names,
        }
