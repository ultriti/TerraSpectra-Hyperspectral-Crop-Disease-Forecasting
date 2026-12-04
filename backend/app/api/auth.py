from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from passlib.context import CryptContext
import jwt
import datetime

router = APIRouter()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Secret key for JWT (In production, this should be in a .env file)
SECRET_KEY = "terraspectra_super_secret_key"
ALGORITHM = "HS256"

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
    
    # Generate Real JWT Token
    expire = datetime.datetime.utcnow() + datetime.timedelta(hours=24)
    token = jwt.encode({"sub": user.email, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)
        
    return {"message": "Login successful", "access_token": token, "token_type": "bearer"}