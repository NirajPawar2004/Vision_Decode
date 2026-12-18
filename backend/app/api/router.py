"""Versioned API v1 router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from app.api import (
    routes_dna,
    routes_management,
    routes_recognition,
    routes_system,
    routes_toolkit,
    routes_training,
    routes_writers,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(routes_system.router)
api_v1_router.include_router(routes_writers.router)
api_v1_router.include_router(routes_training.router)
api_v1_router.include_router(routes_dna.router)
api_v1_router.include_router(routes_recognition.router)
api_v1_router.include_router(routes_toolkit.router)
api_v1_router.include_router(routes_management.router)
