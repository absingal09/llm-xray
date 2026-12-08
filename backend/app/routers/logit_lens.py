from fastapi import APIRouter

from .. import model as M
from .. import schemas as S
from ..services import logit_lens as LL

router = APIRouter(prefix="/api")


@router.post("/logit-lens", response_model=S.LogitLensResponse)
def logit_lens(req: S.LogitLensRequest):
    with M.LOCK:
        return LL.logit_lens(req)
