"""
Session Manager for ICU Guardian
=================================
Implements session and memory management for tracking patient
history and maintaining context across assessments.

Key Features:
- InMemorySessionService implementation
- Patient history tracking
- Trend data storage
- Context preservation for continuous monitoring
"""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import uuid


@dataclass
class VitalReading:
    """Represents a single vital signs reading."""
    timestamp: str
    heart_rate: Optional[int] = None
    blood_pressure_systolic: Optional[int] = None
    blood_pressure_diastolic: Optional[int] = None
    respiratory_rate: Optional[int] = None
    oxygen_saturation: Optional[float] = None
    temperature: Optional[float] = None
    gcs_score: Optional[int] = None


@dataclass
class LabReading:
    """Represents a single lab results reading."""
    timestamp: str
    lactate: Optional[float] = None
    creatinine: Optional[float] = None
    white_blood_cells: Optional[float] = None
    hemoglobin: Optional[float] = None
    platelets: Optional[int] = None
    potassium: Optional[float] = None
    sodium: Optional[float] = None
    bun: Optional[float] = None


@dataclass
class RiskAssessmentRecord:
    """Records a risk assessment for historical tracking."""
    timestamp: str
    risk_score: int
    risk_level: str
    risk_factors: List[str]
    recommendations: List[str]
    evaluation_score: float


@dataclass
class PatientSession:
    """
    Maintains all session data for a patient.
    This implements the InMemorySessionService pattern.
    """
    session_id: str
    patient_id: str
    created_at: str
    updated_at: str
    
    # Patient demographics and context
    patient_info: Dict[str, Any] = field(default_factory=dict)
    
    # Historical data
    vital_history: List[VitalReading] = field(default_factory=list)
    lab_history: List[LabReading] = field(default_factory=list)
    risk_history: List[RiskAssessmentRecord] = field(default_factory=list)
    
    # Session state
    state: Dict[str, Any] = field(default_factory=dict)
    
    # Conversation/interaction memory
    interaction_history: List[Dict[str, Any]] = field(default_factory=list)
    
    def add_vital_reading(self, reading: VitalReading):
        """Add a vital signs reading to history."""
        self.vital_history.append(reading)
        self.updated_at = datetime.utcnow().isoformat()
        # Keep only last 48 hours of readings (assuming readings every 15 min = ~192 readings)
        if len(self.vital_history) > 200:
            self.vital_history = self.vital_history[-200:]
    
    def add_lab_reading(self, reading: LabReading):
        """Add a lab result to history."""
        self.lab_history.append(reading)
        self.updated_at = datetime.utcnow().isoformat()
        # Keep only last 7 days of lab results
        if len(self.lab_history) > 50:
            self.lab_history = self.lab_history[-50:]
    
    def add_risk_assessment(self, assessment: RiskAssessmentRecord):
        """Add a risk assessment to history."""
        self.risk_history.append(assessment)
        self.updated_at = datetime.utcnow().isoformat()
    
    def get_recent_vitals(self, hours: int = 6) -> List[VitalReading]:
        """Get vital readings from the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [
            v for v in self.vital_history
            if datetime.fromisoformat(v.timestamp.replace('Z', '')) > cutoff
        ]
    
    def get_recent_labs(self, hours: int = 24) -> List[LabReading]:
        """Get lab readings from the last N hours."""
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return [
            l for l in self.lab_history
            if datetime.fromisoformat(l.timestamp.replace('Z', '')) > cutoff
        ]
    
    def get_risk_trend(self, count: int = 5) -> List[int]:
        """Get the last N risk scores for trend analysis."""
        return [r.risk_score for r in self.risk_history[-count:]]
    
    def set_state(self, key: str, value: Any):
        """Set a state variable."""
        self.state[key] = value
        self.updated_at = datetime.utcnow().isoformat()
    
    def get_state(self, key: str, default: Any = None) -> Any:
        """Get a state variable."""
        return self.state.get(key, default)
    
    def add_interaction(self, agent: str, action: str, data: Dict[str, Any]):
        """Record an agent interaction for memory."""
        self.interaction_history.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": agent,
            "action": action,
            "data": data
        })
        # Keep only last 100 interactions
        if len(self.interaction_history) > 100:
            self.interaction_history = self.interaction_history[-100:]
    
    def to_context_string(self) -> str:
        """Convert session data to a context string for LLM."""
        context_parts = []
        
        # Patient info
        if self.patient_info:
            context_parts.append(f"Patient Info: {json.dumps(self.patient_info)}")
        
        # Recent vitals summary
        recent_vitals = self.get_recent_vitals(hours=4)
        if recent_vitals:
            latest = recent_vitals[-1]
            context_parts.append(
                f"Latest Vitals: HR={latest.heart_rate}, "
                f"BP={latest.blood_pressure_systolic}/{latest.blood_pressure_diastolic}, "
                f"RR={latest.respiratory_rate}, SpO2={latest.oxygen_saturation}, "
                f"Temp={latest.temperature}, GCS={latest.gcs_score}"
            )
            context_parts.append(f"Vital readings in last 4 hours: {len(recent_vitals)}")
        
        # Recent labs summary
        recent_labs = self.get_recent_labs(hours=24)
        if recent_labs:
            latest = recent_labs[-1]
            context_parts.append(
                f"Latest Labs: Lactate={latest.lactate}, Cr={latest.creatinine}, "
                f"WBC={latest.white_blood_cells}, Hgb={latest.hemoglobin}"
            )
        
        # Risk trend
        risk_trend = self.get_risk_trend(5)
        if risk_trend:
            trend_direction = "↑" if len(risk_trend) > 1 and risk_trend[-1] > risk_trend[0] else "↓"
            context_parts.append(f"Risk Score Trend: {risk_trend} {trend_direction}")
        
        return "\n".join(context_parts)


class InMemorySessionService:
    """
    In-memory session service for managing patient sessions.
    Implements the session management pattern from the course.
    """
    
    def __init__(self):
        self.sessions: Dict[str, PatientSession] = {}
        self.patient_to_session: Dict[str, str] = {}  # Maps patient_id to session_id
    
    def create_session(self, patient_id: str, patient_info: Dict[str, Any] = None) -> PatientSession:
        """Create a new session for a patient."""
        session_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        
        session = PatientSession(
            session_id=session_id,
            patient_id=patient_id,
            created_at=now,
            updated_at=now,
            patient_info=patient_info or {}
        )
        
        self.sessions[session_id] = session
        self.patient_to_session[patient_id] = session_id
        
        return session
    
    def get_session(self, session_id: str) -> Optional[PatientSession]:
        """Get a session by ID."""
        return self.sessions.get(session_id)
    
    def get_session_by_patient(self, patient_id: str) -> Optional[PatientSession]:
        """Get a session by patient ID."""
        session_id = self.patient_to_session.get(patient_id)
        if session_id:
            return self.sessions.get(session_id)
        return None
    
    def get_or_create_session(self, patient_id: str, patient_info: Dict[str, Any] = None) -> PatientSession:
        """Get existing session or create a new one."""
        session = self.get_session_by_patient(patient_id)
        if session:
            return session
        return self.create_session(patient_id, patient_info)
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        session = self.sessions.get(session_id)
        if session:
            del self.sessions[session_id]
            if session.patient_id in self.patient_to_session:
                del self.patient_to_session[session.patient_id]
            return True
        return False
    
    def list_sessions(self) -> List[PatientSession]:
        """List all active sessions."""
        return list(self.sessions.values())
    
    def cleanup_old_sessions(self, max_age_hours: int = 72):
        """Remove sessions older than specified hours."""
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        sessions_to_remove = []
        
        for session_id, session in self.sessions.items():
            updated = datetime.fromisoformat(session.updated_at)
            if updated < cutoff:
                sessions_to_remove.append(session_id)
        
        for session_id in sessions_to_remove:
            self.delete_session(session_id)
        
        return len(sessions_to_remove)


class MemoryBank:
    """
    Long-term memory storage for cross-session learning.
    Implements the Memory Bank pattern from the course.
    """
    
    def __init__(self):
        # Stores patterns learned across patients
        self.risk_patterns: List[Dict[str, Any]] = []
        
        # Stores successful interventions
        self.intervention_outcomes: List[Dict[str, Any]] = []
        
        # Aggregate statistics
        self.statistics: Dict[str, Any] = {
            "total_assessments": 0,
            "risk_level_distribution": defaultdict(int),
            "common_risk_factors": defaultdict(int),
            "avg_risk_by_factor": defaultdict(list)
        }
    
    def record_assessment_outcome(
        self,
        risk_factors: List[str],
        risk_score: int,
        risk_level: str,
        outcome: str = None
    ):
        """Record an assessment for pattern learning."""
        self.statistics["total_assessments"] += 1
        self.statistics["risk_level_distribution"][risk_level] += 1
        
        for factor in risk_factors:
            self.statistics["common_risk_factors"][factor] += 1
            self.statistics["avg_risk_by_factor"][factor].append(risk_score)
        
        if outcome:
            self.intervention_outcomes.append({
                "timestamp": datetime.utcnow().isoformat(),
                "risk_factors": risk_factors,
                "risk_score": risk_score,
                "outcome": outcome
            })
    
    def get_common_risk_factors(self, top_n: int = 10) -> List[tuple]:
        """Get the most common risk factors."""
        factors = self.statistics["common_risk_factors"]
        sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
        return sorted_factors[:top_n]
    
    def get_average_risk_for_factor(self, factor: str) -> float:
        """Get the average risk score when a factor is present."""
        scores = self.statistics["avg_risk_by_factor"].get(factor, [])
        if scores:
            return sum(scores) / len(scores)
        return 0.0
    
    def get_memory_context(self) -> str:
        """Generate context from memory for LLM."""
        common_factors = self.get_common_risk_factors(5)
        
        context = "Historical Patterns from Memory Bank:\n"
        context += f"- Total assessments analyzed: {self.statistics['total_assessments']}\n"
        context += "- Most common risk factors:\n"
        
        for factor, count in common_factors:
            avg_risk = self.get_average_risk_for_factor(factor)
            context += f"  • {factor}: seen {count} times, avg risk score {avg_risk:.1f}\n"
        
        return context


# Global instances
session_service = InMemorySessionService()
memory_bank = MemoryBank()


# Example usage and testing
if __name__ == "__main__":
    print("Session Manager Demo\n" + "="*50)
    
    # Create a session for a patient
    session = session_service.create_session(
        patient_id="P12345",
        patient_info={
            "name": "John Doe",
            "age": 65,
            "admission_reason": "Sepsis",
            "comorbidities": ["Diabetes", "Hypertension"]
        }
    )
    
    print(f"Created session: {session.session_id}")
    
    # Add some vital readings
    for i in range(5):
        vital = VitalReading(
            timestamp=(datetime.utcnow() - timedelta(hours=i)).isoformat(),
            heart_rate=90 + i * 5,
            blood_pressure_systolic=110 - i * 3,
            blood_pressure_diastolic=70 - i * 2,
            respiratory_rate=18 + i,
            oxygen_saturation=96 - i * 0.5,
            temperature=37.5 + i * 0.2,
            gcs_score=15 - (i // 2)
        )
        session.add_vital_reading(vital)
    
    # Add some lab readings
    lab = LabReading(
        timestamp=datetime.utcnow().isoformat(),
        lactate=2.5,
        creatinine=1.4,
        white_blood_cells=12.5,
        hemoglobin=11.2,
        platelets=180
    )
    session.add_lab_reading(lab)
    
    # Add a risk assessment
    assessment = RiskAssessmentRecord(
        timestamp=datetime.utcnow().isoformat(),
        risk_score=65,
        risk_level="MEDIUM",
        risk_factors=["Elevated lactate", "Tachycardia", "Low BP trend"],
        recommendations=["Monitor closely", "Consider fluid resuscitation"],
        evaluation_score=0.85
    )
    session.add_risk_assessment(assessment)
    
    # Print session context
    print("\nSession Context:")
    print("-" * 40)
    print(session.to_context_string())
    
    # Test memory bank
    print("\n" + "="*50)
    print("Memory Bank Demo")
    print("="*50)
    
    # Record some assessments
    memory_bank.record_assessment_outcome(
        risk_factors=["Elevated lactate", "Tachycardia"],
        risk_score=75,
        risk_level="HIGH"
    )
    memory_bank.record_assessment_outcome(
        risk_factors=["Low BP", "Tachycardia", "Fever"],
        risk_score=82,
        risk_level="HIGH"
    )
    memory_bank.record_assessment_outcome(
        risk_factors=["Elevated lactate", "Low SpO2"],
        risk_score=68,
        risk_level="MEDIUM"
    )
    
    print(memory_bank.get_memory_context())
