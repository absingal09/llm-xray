from fastapi import APIRouter

from .. import schemas as S
from ..services import tokenizer as T

router = APIRouter(prefix="/api")


@router.get("/tokenizers", response_model=S.TokenizersResponse)
def tokenizers():
    return T.list_tokenizers()


@router.get("/sentences", response_model=S.SentencesResponse)
def sentences():
    d = T.load_sentences()
    return S.SentencesResponse(languages=d["languages"], sets=d["sets"])


@router.post("/tokenize", response_model=S.TokenizeResponse)
def tokenize(req: S.TokenizeRequest):
    return T.tokenize(req)


@router.post("/tokenize/compare", response_model=S.CompareResponse)
def compare(req: S.CompareRequest):
    return T.compare(req)
