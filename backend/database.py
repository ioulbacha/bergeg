from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://smart_mobility_user:secure_password_123@db:5432/smart_mobility_db")

#engine = create_engine(DATABASE_URL)
engine = create_engine(
    DATABASE_URL,
    pool_size=5,
    max_overflow=10,
    pool_timeout=10,       # Stop hanging requests after 10s
    pool_recycle=1800,
    pool_pre_ping=True     # Test connection health before issuing queries
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

