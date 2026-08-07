import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime
from database import Base

class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    url = Column(String)
    status = Column(String, default="active")  # active, paused, stopped
    hours_recorded = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)