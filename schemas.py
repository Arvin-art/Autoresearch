"""
Pydantic v2 models for grammar-constrained extraction via Groq json_schema mode.
Key fix: VitalsInfo.bp is str → Groq's sampler always emits "145/90" not 145/90.
"""
from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, field_validator


class PatientInfo(BaseModel):
    age: int = 0
    gender: str = ""


class DiagnosesInfo(BaseModel):
    primary: str = ""
    secondary: List[str] = []

    @field_validator("primary", mode="before")
    @classmethod
    def coerce_primary(cls, v: Any) -> str:
        if isinstance(v, list):
            return v[0] if v else ""
        return str(v) if v is not None else ""


class MedicationItem(BaseModel):
    name: str = ""
    dose: str = ""
    frequency: str = ""


class DiscontinuedMedItem(BaseModel):
    name: str = ""
    dose: str = ""
    reason: str = ""


class MedicationsInfo(BaseModel):
    current: List[MedicationItem] = []
    discontinued: List[DiscontinuedMedItem] = []


class LabItem(BaseModel):
    test: str = ""
    value: Optional[float] = None  # Optional: non-numeric → None, not 0.0 (avoids wrong-value penalty in scorer)
    unit: str = ""
    flag: str = ""

    @field_validator("value", mode="before")
    @classmethod
    def coerce_value(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None


class VitalsInfo(BaseModel):
    bp: str = ""        # MUST be str — prevents "bp": 145/90 unquoted JSON syntax error
    hr: int = 0
    temp_c: float = 0.0
    spo2_pct: int = 0


class DatesInfo(BaseModel):
    symptom_onset: str = ""
    admission: str = ""

    @field_validator("symptom_onset", "admission", mode="before")
    @classmethod
    def coerce_date(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v)


class ClinicalExtraction(BaseModel):
    patient: PatientInfo = PatientInfo()
    chief_complaint: str = ""
    diagnoses: DiagnosesInfo = DiagnosesInfo()
    medications: MedicationsInfo = MedicationsInfo()
    allergies: List[str] = []
    labs: List[LabItem] = []
    vitals: VitalsInfo = VitalsInfo()
    dates: DatesInfo = DatesInfo()
    negated_symptoms: List[str] = []

    @field_validator("allergies", mode="before")
    @classmethod
    def coerce_allergies(cls, v: Any) -> List[str]:
        """Coerce allergy dicts to strings: {"name": "X", "reaction": "Y"} → "X: Y" """
        if not isinstance(v, list):
            return []
        result: List[str] = []
        for item in v:
            if isinstance(item, dict):
                name = item.get("name", "")
                reaction = item.get("reaction", "")
                result.append(f"{name}: {reaction}" if reaction else name)
            elif isinstance(item, str):
                result.append(item)
        return result
