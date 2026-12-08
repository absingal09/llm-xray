from fastapi import APIRouter

from .. import model as M
from .. import schemas as S

router = APIRouter(prefix="/api")


@router.get("/health", response_model=S.Health)
def health():
    m = M.get_model()
    c = m.cfg
    return S.Health(stub=False, device=str(c.device).split(":")[0], n_layers=c.n_layers, n_heads=c.n_heads,
                    d_model=c.d_model, n_ctx=c.n_ctx)
