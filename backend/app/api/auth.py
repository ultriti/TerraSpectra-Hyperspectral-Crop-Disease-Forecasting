from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from passlib.context import CryptContext

router = APIRouter()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Fake database for testing (Team lead will connect to real DB later)
fake_users_db = {}

class UserAuth(BaseModel):
    email: str
    password: str

@router.post("/register")
def register(user: UserAuth):
    if user.email in fake_users_db:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed_password = pwd_context.hash(user.password)
    fake_users_db[user.email] = hashed_password
    return {"message": "User registered successfully"}

@router.post("/login")
def login(user: UserAuth):
    if user.email not in fake_users_db:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    if not pwd_context.verify(user.password, fake_users_db[user.email]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
        
    return {"message": "Login successful", "token": "fake-jwt-token-123"}