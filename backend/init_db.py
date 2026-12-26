from backend.app.database import Base, engine
from backend.app.models import PredictionHistory

print("Creating database tables...")

Base.metadata.create_all(bind=engine)

print("Database tables created successfully!")
print("Table: prediction_history")
