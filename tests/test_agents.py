"""
Unit Tests for ICU Guardian
============================
Tests for tools, session management, and agent functionality.
"""

import pytest
import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.clinical_tools import (
    calculate_ews_tool,
    analyze_trends_tool,
    check_critical_values_tool,
    search_protocols_tool
)
from utils.session_manager import (
    InMemorySessionService,
    MemoryBank,
    VitalReading,
    LabReading
)
from utils.observability import ObservabilityManager


class TestEWSCalculator:
    """Tests for Early Warning Score calculator."""
    
    def test_normal_vitals_low_score(self):
        """Normal vitals should produce low EWS."""
        result = calculate_ews_tool(
            heart_rate=75,
            systolic_bp=120,
            respiratory_rate=16,
            temperature=37.0,
            oxygen_saturation=98
        )
        assert result.total_score <= 2
        assert result.risk_level == "LOW"
    
    def test_critical_vitals_high_score(self):
        """Critical vitals should produce high EWS."""
        result = calculate_ews_tool(
            heart_rate=135,
            systolic_bp=80,
            respiratory_rate=28,
            temperature=39.5,
            oxygen_saturation=88
        )
        assert result.total_score >= 7
        assert result.risk_level in ["HIGH", "CRITICAL"]
    
    def test_tachycardia_scoring(self):
        """Test heart rate scoring."""
        # Mild tachycardia
        result1 = calculate_ews_tool(
            heart_rate=100,
            systolic_bp=120,
            respiratory_rate=16,
            temperature=37.0,
            oxygen_saturation=98
        )
        
        # Severe tachycardia
        result2 = calculate_ews_tool(
            heart_rate=140,
            systolic_bp=120,
            respiratory_rate=16,
            temperature=37.0,
            oxygen_saturation=98
        )
        
        assert result2.component_scores["heart_rate"] > result1.component_scores["heart_rate"]
    
    def test_hypotension_scoring(self):
        """Test blood pressure scoring."""
        result = calculate_ews_tool(
            heart_rate=80,
            systolic_bp=85,
            respiratory_rate=16,
            temperature=37.0,
            oxygen_saturation=98
        )
        assert result.component_scores["systolic_bp"] == 3
        assert "hypotension" in " ".join(result.abnormal_parameters).lower()


class TestTrendAnalyzer:
    """Tests for trend analysis tool."""
    
    def test_stable_trend(self):
        """Values with minimal change should be stable."""
        result = analyze_trends_tool(
            parameter_name="heart_rate",
            values=[80, 82, 79, 81, 80],
            timestamps=["T1", "T2", "T3", "T4", "T5"]
        )
        assert result.trend_direction == "stable"
        assert result.concern_level == "low"
    
    def test_deteriorating_trend(self):
        """Increasing heart rate should be deteriorating."""
        result = analyze_trends_tool(
            parameter_name="heart_rate",
            values=[80, 90, 100, 110, 120],
            timestamps=["T1", "T2", "T3", "T4", "T5"]
        )
        assert "deteriorating" in result.trend_direction
        assert result.change_percentage > 0
    
    def test_improving_trend_for_vitals(self):
        """Decreasing heart rate should be improving."""
        result = analyze_trends_tool(
            parameter_name="heart_rate",
            values=[120, 110, 100, 90, 80],
            timestamps=["T1", "T2", "T3", "T4", "T5"]
        )
        assert "improving" in result.trend_direction
    
    def test_insufficient_data(self):
        """Single value should return insufficient data."""
        result = analyze_trends_tool(
            parameter_name="heart_rate",
            values=[80],
            timestamps=["T1"]
        )
        assert result.trend_direction == "insufficient_data"


class TestCriticalValueChecker:
    """Tests for critical value checking."""
    
    def test_normal_value(self):
        """Normal values should not be critical."""
        result = check_critical_values_tool("heart_rate", 75)
        assert not result.is_critical
        assert result.severity == "normal"
    
    def test_critical_lactate(self):
        """Very high lactate should be critical."""
        result = check_critical_values_tool("lactate", 5.0)
        assert result.is_critical
        assert result.severity == "critical"
    
    def test_abnormal_but_not_critical(self):
        """Mildly abnormal values should not be critical."""
        result = check_critical_values_tool("heart_rate", 105)
        assert not result.is_critical
        assert result.severity in ["abnormal", "normal"]
    
    def test_unknown_parameter(self):
        """Unknown parameters should return unknown severity."""
        result = check_critical_values_tool("unknown_param", 50)
        assert result.severity == "unknown"


class TestProtocolSearch:
    """Tests for clinical protocol search."""
    
    def test_sepsis_protocol(self):
        """Sepsis risk factors should return sepsis protocol."""
        result = search_protocols_tool(
            risk_factors=["Elevated lactate", "Fever", "Hypotension"]
        )
        assert len(result) > 0
        protocol_names = [p["protocol_name"].lower() for p in result]
        assert any("sepsis" in name for name in protocol_names)
    
    def test_respiratory_protocol(self):
        """Respiratory risk factors should return respiratory protocol."""
        result = search_protocols_tool(
            risk_factors=["Low oxygen saturation", "Tachypnea"]
        )
        assert len(result) > 0
    
    def test_no_matching_protocols(self):
        """Unrelated factors should return empty or low relevance."""
        result = search_protocols_tool(
            risk_factors=["Minor headache"]
        )
        # Should return empty or low relevance results
        assert len(result) == 0 or all(p["relevance_score"] < 2 for p in result)


class TestSessionManager:
    """Tests for session management."""
    
    def test_create_session(self):
        """Test session creation."""
        service = InMemorySessionService()
        session = service.create_session("P12345")
        
        assert session is not None
        assert session.patient_id == "P12345"
        assert session.session_id is not None
    
    def test_get_session(self):
        """Test session retrieval."""
        service = InMemorySessionService()
        created = service.create_session("P12345")
        retrieved = service.get_session_by_patient("P12345")
        
        assert retrieved is not None
        assert retrieved.session_id == created.session_id
    
    def test_vital_history(self):
        """Test vital sign history tracking."""
        service = InMemorySessionService()
        session = service.create_session("P12345")
        
        # Add vitals
        for i in range(5):
            session.add_vital_reading(VitalReading(
                timestamp=f"2025-11-30T{10+i}:00:00Z",
                heart_rate=80 + i * 5
            ))
        
        assert len(session.vital_history) == 5
    
    def test_risk_trend(self):
        """Test risk score trend tracking."""
        from utils.session_manager import RiskAssessmentRecord
        
        service = InMemorySessionService()
        session = service.create_session("P12345")
        
        # Add risk assessments
        for score in [50, 55, 60, 65, 70]:
            session.add_risk_assessment(RiskAssessmentRecord(
                timestamp="2025-11-30T10:00:00Z",
                risk_score=score,
                risk_level="MEDIUM",
                risk_factors=[],
                recommendations=[],
                evaluation_score=0.9
            ))
        
        trend = session.get_risk_trend(5)
        assert trend == [50, 55, 60, 65, 70]


class TestMemoryBank:
    """Tests for long-term memory bank."""
    
    def test_record_assessment(self):
        """Test recording assessments."""
        bank = MemoryBank()
        bank.record_assessment_outcome(
            risk_factors=["Tachycardia", "Hypotension"],
            risk_score=75,
            risk_level="HIGH"
        )
        
        assert bank.statistics["total_assessments"] == 1
        assert bank.statistics["risk_level_distribution"]["HIGH"] == 1
    
    def test_common_risk_factors(self):
        """Test tracking common risk factors."""
        bank = MemoryBank()
        
        for _ in range(5):
            bank.record_assessment_outcome(
                risk_factors=["Tachycardia"],
                risk_score=60,
                risk_level="MEDIUM"
            )
        
        for _ in range(3):
            bank.record_assessment_outcome(
                risk_factors=["Hypotension"],
                risk_score=70,
                risk_level="HIGH"
            )
        
        common = bank.get_common_risk_factors(2)
        assert common[0][0] == "Tachycardia"
        assert common[0][1] == 5


class TestObservability:
    """Tests for observability features."""
    
    def test_trace_creation(self):
        """Test trace creation."""
        obs = ObservabilityManager("test")
        
        with obs.start_trace("test_operation", patient_id="P123") as trace_id:
            assert trace_id is not None
            assert len(trace_id) > 0
    
    def test_span_creation(self):
        """Test span creation within trace."""
        obs = ObservabilityManager("test")
        
        with obs.start_trace("test_operation") as trace_id:
            with obs.start_span("TestAgent", "test_action") as span:
                assert span is not None
                assert span.trace_id == trace_id
    
    def test_metrics_recording(self):
        """Test metrics recording."""
        obs = ObservabilityManager("test")
        obs.metrics.record_prediction(100.0, 75, "HIGH")
        
        summary = obs.get_metrics_summary()
        assert summary["total_predictions"] == 1
        assert summary["alerts_by_level"]["HIGH"] == 1


# Async test for orchestrator
@pytest.mark.asyncio
async def test_orchestrator_basic():
    """Test basic orchestrator functionality."""
    from agents.orchestrator import ICURiskOrchestrator
    
    orchestrator = ICURiskOrchestrator()
    
    patient_data = {
        "patient_id": "TEST-001",
        "vitals": {
            "heart_rate": 100,
            "blood_pressure_systolic": 110,
            "blood_pressure_diastolic": 70,
            "respiratory_rate": 18,
            "oxygen_saturation": 95,
            "temperature": 37.5,
            "gcs_score": 15
        },
        "labs": {
            "lactate": 1.5,
            "creatinine": 1.0,
            "white_blood_cells": 10.0,
            "hemoglobin": 12.0,
            "platelets": 200
        }
    }
    
    prediction = await orchestrator.predict_risk(patient_data)
    
    assert prediction is not None
    assert prediction.patient_id == "TEST-001"
    assert 0 <= prediction.risk_score <= 100
    assert prediction.risk_level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert len(prediction.recommendations) > 0


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
