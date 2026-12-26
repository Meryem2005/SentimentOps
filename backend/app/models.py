
from sqlalchemy import Column, Integer, String, Float, Text, DateTime
from sqlalchemy.sql import func

from backend.app.database import Base


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)

    text = Column(Text, nullable=False)

    sentiment = Column(String(20), nullable=False)

    label = Column(Integer, nullable=False)

    confidence = Column(Float, nullable=False)

    model_version = Column(String(50), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
