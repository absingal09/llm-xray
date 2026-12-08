from fastapi import APIRouter

from .. import model as M
from .. import schemas as S
from ..services import attention as A

router = APIRouter(prefix="/api")


@router.post("/attention", response_model=S.AttentionResponse)
def attention(req: S.AttentionRequest):
    with M.LOCK:
        return A.attention(req)


@router.post("/attention/induction", response_model=S.InductionResponse)
def induction(req: S.InductionRequest):
    with M.LOCK:
        return A.induction(req)
