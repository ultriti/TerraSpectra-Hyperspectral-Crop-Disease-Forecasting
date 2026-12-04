from fastapi import APIRouter
from app.api.v1.routes.Hy import router as hy_router
from app.api.v1.routes.analytics import router as analytics_router
from app.api.v1.routes.crop_models import router as crop_models_router
from app.api.v1.routes.hyperspectral import router as hsi_router
from app.api.v1.routes.map_capture import router as map_capture_router

api_router = APIRouter()
api_router.include_router(hy_router)
api_router.include_router(hsi_router)
api_router.include_router(analytics_router)
api_router.include_router(crop_models_router)
api_router.include_router(map_capture_router)
