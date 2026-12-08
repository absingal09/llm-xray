from fastapi import APIRouter

from .. import model as M
from .. import schemas as S
from ..services import steering as ST

router = APIRouter(prefix="/api")


@router.post("/steering/generate", response_model=S.SteeringResponse)
def generate(req: S.SteeringRequest):
    with M.LOCK:
        return ST.generate(req)


@router.post("/steering/sweep", response_model=S.SweepResponse)
def sweep(req: S.SweepRequest):
    with M.LOCK:
        return ST.sweep(req)
