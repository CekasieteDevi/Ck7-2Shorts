"""Shared pydantic models for clip candidates, used by detect/rank/export."""

from pydantic import BaseModel, Field

CLIP_TYPES = ("clutch", "fail", "reaccion", "humor", "informativo")


class ClipCandidate(BaseModel):
    start: float
    end: float
    hook: str
    tipo: str = Field(pattern="^(" + "|".join(CLIP_TYPES) + ")$")
    score: float = Field(ge=0, le=100)
    razon: str
    titulo_sugerido: str
    corte_sugerido_inicio: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


class DetectionResponse(BaseModel):
    clips: list[ClipCandidate] = Field(default_factory=list)


CLIP_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number", "description": "Timestamp de inicio en segundos, dentro del rango de este bloque de transcript"},
                    "end": {"type": "number", "description": "Timestamp de fin en segundos"},
                    "hook": {"type": "string", "description": "Frase o momento exacto que engancha en los primeros 2 segundos del clip"},
                    "tipo": {"type": "string", "enum": list(CLIP_TYPES)},
                    "score": {"type": "number", "minimum": 0, "maximum": 100, "description": "Potencial viral estimado, 0-100"},
                    "razon": {"type": "string", "description": "Por que este momento tiene potencial de short"},
                    "titulo_sugerido": {"type": "string"},
                    "corte_sugerido_inicio": {"type": "string", "description": "Justificacion de por que el corte arranca justo ahi (en el momento de tension, no antes)"},
                },
                "required": ["start", "end", "hook", "tipo", "score", "razon", "titulo_sugerido", "corte_sugerido_inicio"],
            },
        },
    },
    "required": ["clips"],
}
