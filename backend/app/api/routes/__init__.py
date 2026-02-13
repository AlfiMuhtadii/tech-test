from fastapi import APIRouter
from app.api.routes.gap_analyses import router as gap_analyses_router
from app.api.routes.debug import router as debug_router

router = APIRouter()
router.include_router(gap_analyses_router)
router.include_router(debug_router)
