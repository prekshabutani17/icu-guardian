"""
ICU Guardian - Orchestrator Agent
==================================
The central coordinator that manages the multi-agent pipeline for
ICU patient risk assessment.

This orchestrator implements:
- Parallel agent execution for data analysis
- Sequential agent flow for risk assessment
- Session management for patient history
- Comprehensive observability

Architecture:
    Orchestrator
    ├── [Parallel]
    │   ├── Data Processor Agent
    │   ├── Vitals Analyzer Agent
    │   └── Lab Analyzer Agent
    └── [Sequential]
        ├── Risk Assessment Agent
        ├── Recommendation Agent
        └── Evaluation Agent
"""

import asyncio
import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.observability import ObservabilityManager, traced
from utils.session_manager import (
    InMemorySessionService, MemoryBank, PatientSession,
    VitalReading, LabReading, RiskAssessmentRecord
)
from tools.clinical_tools import (
    calculate_ews_tool, analyze_trends_tool,
    check_critical_values_tool, search_protocols_tool,
    EWSResult, TrendResult, CriticalValueResult
)

# Try to import Google GenAI - graceful fallback if not available
GENAI_AVAILABLE = False
genai = None
try:
    import google.generativeai as genai
    # Test if the module has what we need
    if hasattr(genai, 'GenerativeModel'):
        GENAI_AVAILABLE = True
    else:
        print("Note: google-generativeai version too old. Running in simulation mode.")
except ImportError:
    print("Note: google-generativeai not installed. Running in simulation mode.")
except Exception as e:
    print(f"Note: Could not load google-generativeai ({e}). Running in simulation mode.")


# =============================================================================
# Data Classes for Agent Communication
# =============================================================================

@dataclass
class PatientData:
    """Input data structure for patient assessment."""
    patient_id: str
    timestamp: str
    vitals: Dict[str, Any]
    labs: Dict[str, Any]
    demographics: Dict[str, Any] = field(default_factory=dict)
    history: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    """Result from an analyzer agent."""
    agent_name: str
    findings: List[str]
    risk_factors: List[str]
    risk_contribution: int  # 0-100 contribution to overall risk
    raw_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskPrediction:
    """Final risk prediction output."""
    patient_id: str
    timestamp: str
    risk_score: int  # 0-100
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    risk_factors: List[str]
    recommendations: List[str]
    confidence: float
    ews_score: int
    trend_analysis: Dict[str, str]
    evaluation: Dict[str, Any]
    trace_id: str


# =============================================================================
# Sub-Agent Implementations
# =============================================================================

class DataProcessorAgent:
    """
    Validates and normalizes patient data.
    Ensures data quality before analysis.
    """
    
    def __init__(self, obs: ObservabilityManager):
        self.name = "Data_Processor"
        self.obs = obs
    
    async def process(self, patient_data: PatientData) -> Dict[str, Any]:
        """Validate and normalize patient data."""
        with self.obs.start_span(self.name, "process_data"):
            
            self.obs.log_info(
                "data_processing_started",
                patient_id=patient_data.patient_id,
                agent=self.name
            )
            
            validation_result = {
                "is_valid": True,
                "missing_fields": [],
                "warnings": [],
                "normalized_vitals": {},
                "normalized_labs": {}
            }
            
            # Validate required vital signs
            required_vitals = ["heart_rate", "blood_pressure_systolic", 
                            "respiratory_rate", "oxygen_saturation"]
            
            for field in required_vitals:
                if field not in patient_data.vitals or patient_data.vitals[field] is None:
                    validation_result["missing_fields"].append(field)
                    validation_result["is_valid"] = False
            
            # Normalize vitals (handle alternative field names)
            vitals = patient_data.vitals
            normalized_vitals = {
                "heart_rate": vitals.get("heart_rate") or vitals.get("hr"),
                "systolic_bp": vitals.get("blood_pressure_systolic") or vitals.get("sbp"),
                "diastolic_bp": vitals.get("blood_pressure_diastolic") or vitals.get("dbp"),
                "respiratory_rate": vitals.get("respiratory_rate") or vitals.get("rr"),
                "oxygen_saturation": vitals.get("oxygen_saturation") or vitals.get("spo2"),
                "temperature": vitals.get("temperature") or vitals.get("temp"),
                "gcs_score": vitals.get("gcs_score") or vitals.get("gcs") or 15
            }
            validation_result["normalized_vitals"] = normalized_vitals
            
            # Normalize labs
            labs = patient_data.labs
            normalized_labs = {
                "lactate": labs.get("lactate"),
                "creatinine": labs.get("creatinine") or labs.get("cr"),
                "white_blood_cells": labs.get("white_blood_cells") or labs.get("wbc"),
                "hemoglobin": labs.get("hemoglobin") or labs.get("hgb"),
                "platelets": labs.get("platelets") or labs.get("plt"),
                "potassium": labs.get("potassium") or labs.get("k"),
                "sodium": labs.get("sodium") or labs.get("na")
            }
            validation_result["normalized_labs"] = normalized_labs
            
            # Add warnings for edge cases
            if normalized_vitals.get("heart_rate") and normalized_vitals["heart_rate"] > 200:
                validation_result["warnings"].append("Heart rate >200 - verify accuracy")
            
            if normalized_vitals.get("systolic_bp") and normalized_vitals["systolic_bp"] < 50:
                validation_result["warnings"].append("SBP <50 - verify accuracy or check for artifact")
            
            self.obs.log_info(
                "data_processing_completed",
                patient_id=patient_data.patient_id,
                agent=self.name,
                is_valid=validation_result["is_valid"],
                warnings_count=len(validation_result["warnings"])
            )
            
            return validation_result


class VitalsAnalyzerAgent:
    """
    Analyzes vital signs for abnormalities and trends.
    Uses EWS calculation and trend analysis tools.
    """
    
    def __init__(self, obs: ObservabilityManager, model=None):
        self.name = "Vitals_Analyzer"
        self.obs = obs
        self.model = model
    
    async def analyze(
        self, 
        vitals: Dict[str, Any], 
        session: PatientSession = None
    ) -> AnalysisResult:
        """Analyze vital signs and identify risk factors."""
        with self.obs.start_span(self.name, "analyze_vitals"):
            
            findings = []
            risk_factors = []
            risk_contribution = 0
            
            # Calculate Early Warning Score
            ews_result = calculate_ews_tool(
                heart_rate=vitals.get("heart_rate", 80),
                systolic_bp=vitals.get("systolic_bp", 120),
                respiratory_rate=vitals.get("respiratory_rate", 16),
                temperature=vitals.get("temperature", 37.0),
                oxygen_saturation=vitals.get("oxygen_saturation", 98),
                consciousness_level="Alert" if vitals.get("gcs_score", 15) == 15 else "Voice",
                supplemental_oxygen=vitals.get("supplemental_oxygen", False)
            )
            
            findings.append(f"Early Warning Score: {ews_result.total_score}")
            findings.extend(ews_result.abnormal_parameters)
            risk_factors.extend([f"EWS: {p}" for p in ews_result.abnormal_parameters])
            
            # Map EWS to risk contribution
            ews_risk_map = {"LOW": 10, "MEDIUM": 30, "HIGH": 50, "CRITICAL": 70}
            risk_contribution = ews_risk_map.get(ews_result.risk_level, 20)
            
            # Check individual critical values
            critical_params = [
                ("heart_rate", vitals.get("heart_rate")),
                ("systolic_bp", vitals.get("systolic_bp")),
                ("oxygen_saturation", vitals.get("oxygen_saturation")),
                ("temperature", vitals.get("temperature"))
            ]
            
            for param_name, value in critical_params:
                if value is not None:
                    result = check_critical_values_tool(param_name, value)
                    if result.is_critical:
                        findings.append(f"CRITICAL: {result.clinical_significance}")
                        risk_factors.append(f"Critical {param_name}")
                        risk_contribution = min(100, risk_contribution + 20)
                    elif result.severity in ["abnormal", "severely_abnormal"]:
                        findings.append(result.clinical_significance)
            
            # Analyze trends if historical data available
            trend_analysis = {}
            if session and session.vital_history:
                recent_vitals = session.get_recent_vitals(hours=6)
                if len(recent_vitals) >= 2:
                    # Analyze heart rate trend
                    hr_values = [v.heart_rate for v in recent_vitals if v.heart_rate]
                    if hr_values:
                        hr_trend = analyze_trends_tool(
                            "heart_rate", hr_values, 
                            [v.timestamp for v in recent_vitals[:len(hr_values)]]
                        )
                        trend_analysis["heart_rate"] = hr_trend.trend_direction
                        if hr_trend.trend_direction in ["deteriorating", "rapidly_deteriorating"]:
                            risk_factors.append("Deteriorating heart rate trend")
                            risk_contribution = min(100, risk_contribution + 10)
            
            self.obs.log_info(
                "vitals_analysis_completed",
                agent=self.name,
                ews_score=ews_result.total_score,
                ews_level=ews_result.risk_level,
                risk_factors_count=len(risk_factors)
            )
            
            return AnalysisResult(
                agent_name=self.name,
                findings=findings,
                risk_factors=risk_factors,
                risk_contribution=risk_contribution,
                raw_data={
                    "ews_result": asdict(ews_result),
                    "trend_analysis": trend_analysis
                }
            )


class LabAnalyzerAgent:
    """
    Analyzes laboratory results for clinical significance.
    Identifies abnormal values and concerning patterns.
    """
    
    def __init__(self, obs: ObservabilityManager, model=None):
        self.name = "Lab_Analyzer"
        self.obs = obs
        self.model = model
    
    async def analyze(
        self, 
        labs: Dict[str, Any],
        session: PatientSession = None
    ) -> AnalysisResult:
        """Analyze laboratory results and identify risk factors."""
        with self.obs.start_span(self.name, "analyze_labs"):
            
            findings = []
            risk_factors = []
            risk_contribution = 0
            
            # Check each lab value
            lab_params = [
                ("lactate", labs.get("lactate"), "Elevated lactate suggests tissue hypoperfusion"),
                ("creatinine", labs.get("creatinine"), "Elevated creatinine suggests kidney dysfunction"),
                ("white_blood_cells", labs.get("white_blood_cells"), "Abnormal WBC suggests infection/inflammation"),
                ("hemoglobin", labs.get("hemoglobin"), "Low hemoglobin suggests anemia/bleeding"),
                ("platelets", labs.get("platelets"), "Low platelets suggest coagulopathy"),
                ("potassium", labs.get("potassium"), "Abnormal potassium affects cardiac function"),
                ("sodium", labs.get("sodium"), "Abnormal sodium affects neurological function")
            ]
            
            for param_name, value, clinical_note in lab_params:
                if value is not None:
                    result = check_critical_values_tool(param_name, value)
                    
                    if result.is_critical:
                        findings.append(f"CRITICAL: {result.clinical_significance}")
                        risk_factors.append(f"Critical {param_name}: {value}")
                        risk_contribution = min(100, risk_contribution + 25)
                    elif result.severity == "severely_abnormal":
                        findings.append(f"Severely abnormal: {result.clinical_significance}")
                        risk_factors.append(f"Severely abnormal {param_name}")
                        risk_contribution = min(100, risk_contribution + 15)
                    elif result.severity == "abnormal":
                        findings.append(f"Abnormal: {result.clinical_significance}")
                        risk_factors.append(f"Abnormal {param_name}")
                        risk_contribution = min(100, risk_contribution + 5)
            
            # Special check for lactate (key sepsis marker)
            lactate = labs.get("lactate")
            if lactate:
                if lactate >= 4.0:
                    findings.append("Lactate ≥4.0 mmol/L - Consider septic shock")
                    risk_factors.append("Elevated lactate (sepsis concern)")
                    risk_contribution = min(100, risk_contribution + 20)
                elif lactate >= 2.0:
                    findings.append("Lactate 2.0-3.9 mmol/L - Monitor for progression")
            
            # Analyze trends if historical data available
            if session and session.lab_history:
                recent_labs = session.get_recent_labs(hours=24)
                if len(recent_labs) >= 2:
                    # Check lactate trend
                    lactate_values = [l.lactate for l in recent_labs if l.lactate]
                    if lactate_values:
                        lactate_trend = analyze_trends_tool(
                            "lactate", lactate_values,
                            [l.timestamp for l in recent_labs[:len(lactate_values)]]
                        )
                        if lactate_trend.trend_direction in ["deteriorating", "rapidly_deteriorating"]:
                            risk_factors.append("Rising lactate trend")
                            risk_contribution = min(100, risk_contribution + 15)
            
            self.obs.log_info(
                "lab_analysis_completed",
                agent=self.name,
                risk_factors_count=len(risk_factors),
                risk_contribution=risk_contribution
            )
            
            return AnalysisResult(
                agent_name=self.name,
                findings=findings,
                risk_factors=risk_factors,
                risk_contribution=risk_contribution,
                raw_data={"labs_analyzed": list(labs.keys())}
            )


class RiskAssessmentAgent:
    """
    Aggregates findings from all analyzers and calculates
    the final composite risk score.
    """
    
    def __init__(self, obs: ObservabilityManager, model=None):
        self.name = "Risk_Assessment"
        self.obs = obs
        self.model = model
    
    async def assess(
        self,
        vitals_result: AnalysisResult,
        labs_result: AnalysisResult,
        session: PatientSession = None,
        memory_bank: MemoryBank = None
    ) -> Dict[str, Any]:
        """Calculate composite risk score from all analyses."""
        with self.obs.start_span(self.name, "calculate_risk"):
            
            # Combine risk factors
            all_risk_factors = (
                vitals_result.risk_factors + 
                labs_result.risk_factors
            )
            all_risk_factors = list(set(all_risk_factors))  # Deduplicate
            
            # Calculate composite risk score
            # Weight: Vitals 60%, Labs 40%
            raw_score = (
                vitals_result.risk_contribution * 0.6 +
                labs_result.risk_contribution * 0.4
            )
            
            # Adjust based on number of risk factors
            risk_factor_bonus = min(20, len(all_risk_factors) * 3)
            raw_score += risk_factor_bonus
            
            # Check for critical combinations that elevate risk
            critical_combinations = [
                (["hypotension", "tachycardia", "lactate"], 15),
                (["low oxygen", "tachypnea"], 10),
                (["altered consciousness", "fever"], 10)
            ]
            
            risk_factors_lower = [rf.lower() for rf in all_risk_factors]
            for keywords, bonus in critical_combinations:
                if all(any(kw in rf for rf in risk_factors_lower) for kw in keywords):
                    raw_score += bonus
            
            # Consider historical trend from session
            if session:
                risk_trend = session.get_risk_trend(5)
                if len(risk_trend) >= 2:
                    if risk_trend[-1] > risk_trend[0]:
                        raw_score += 5  # Worsening trend
            
            # Incorporate memory bank patterns
            if memory_bank:
                for factor in all_risk_factors[:3]:  # Top 3 factors
                    historical_risk = memory_bank.get_average_risk_for_factor(factor)
                    if historical_risk > 70:
                        raw_score += 5  # Historically high-risk factor
            
            # Cap at 100
            risk_score = min(100, max(0, int(raw_score)))
            
            # Determine risk level
            if risk_score >= 80:
                risk_level = "CRITICAL"
            elif risk_score >= 60:
                risk_level = "HIGH"
            elif risk_score >= 40:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"
            
            self.obs.log_info(
                "risk_assessment_completed",
                agent=self.name,
                risk_score=risk_score,
                risk_level=risk_level,
                risk_factors_count=len(all_risk_factors)
            )
            
            return {
                "risk_score": risk_score,
                "risk_level": risk_level,
                "risk_factors": all_risk_factors,
                "component_scores": {
                    "vitals": vitals_result.risk_contribution,
                    "labs": labs_result.risk_contribution
                }
            }


class RecommendationAgent:
    """
    Generates clinical recommendations based on risk assessment.
    Uses protocol search and clinical knowledge.
    """
    
    def __init__(self, obs: ObservabilityManager, model=None):
        self.name = "Recommendation"
        self.obs = obs
        self.model = model
    
    async def generate(
        self,
        risk_assessment: Dict[str, Any],
        vitals_result: AnalysisResult,
        labs_result: AnalysisResult
    ) -> List[str]:
        """Generate clinical recommendations."""
        with self.obs.start_span(self.name, "generate_recommendations"):
            
            recommendations = []
            risk_factors = risk_assessment["risk_factors"]
            risk_level = risk_assessment["risk_level"]
            
            # Search for relevant protocols
            protocols = search_protocols_tool(risk_factors)
            
            # Add protocol-based recommendations
            for protocol in protocols[:2]:  # Top 2 protocols
                recommendations.append(f"Consider {protocol['protocol_name']}:")
                recommendations.extend(protocol['recommended_actions'][:3])
            
            # Add EWS-based recommendations
            if "ews_result" in vitals_result.raw_data:
                ews_recs = vitals_result.raw_data["ews_result"].get("recommendations", [])
                recommendations.extend(ews_recs)
            
            # Add level-based general recommendations
            if risk_level == "CRITICAL":
                recommendations.insert(0, "⚠️ CRITICAL: Immediate physician evaluation required")
                recommendations.insert(1, "Consider ICU upgrade or rapid response team")
            elif risk_level == "HIGH":
                recommendations.insert(0, "⚠️ HIGH RISK: Urgent clinical review recommended")
                recommendations.insert(1, "Increase monitoring frequency to q15min")
            elif risk_level == "MEDIUM":
                recommendations.insert(0, "Moderate risk - increase monitoring frequency")
            
            # Deduplicate while preserving order
            seen = set()
            unique_recommendations = []
            for rec in recommendations:
                if rec not in seen:
                    seen.add(rec)
                    unique_recommendations.append(rec)
            
            self.obs.log_info(
                "recommendations_generated",
                agent=self.name,
                recommendation_count=len(unique_recommendations)
            )
            
            return unique_recommendations[:10]  # Limit to top 10


class EvaluationAgent:
    """
    Evaluates the quality and consistency of predictions.
    Provides confidence scoring and validation.
    """
    
    def __init__(self, obs: ObservabilityManager, model=None):
        self.name = "Evaluation"
        self.obs = obs
        self.model = model
    
    async def evaluate(
        self,
        risk_assessment: Dict[str, Any],
        vitals_result: AnalysisResult,
        labs_result: AnalysisResult,
        data_validation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate prediction quality."""
        with self.obs.start_span(self.name, "evaluate_prediction"):
            
            evaluation = {
                "consistency_score": 0.0,
                "confidence_score": 0.0,
                "completeness_score": 0.0,
                "clinical_validity": "VALID",
                "warnings": [],
                "overall_quality": "UNKNOWN"
            }
            
            # Check consistency between agents
            vitals_risk = vitals_result.risk_contribution
            labs_risk = labs_result.risk_contribution
            final_score = risk_assessment["risk_score"]
            
            # Agents should roughly agree
            risk_spread = max(vitals_risk, labs_risk) - min(vitals_risk, labs_risk)
            if risk_spread < 20:
                evaluation["consistency_score"] = 1.0
            elif risk_spread < 40:
                evaluation["consistency_score"] = 0.8
            else:
                evaluation["consistency_score"] = 0.6
                evaluation["warnings"].append("Large discrepancy between vital and lab risk scores")
            
            # Check data completeness
            if data_validation["is_valid"]:
                evaluation["completeness_score"] = 1.0
            else:
                missing_count = len(data_validation["missing_fields"])
                evaluation["completeness_score"] = max(0.5, 1 - (missing_count * 0.15))
                evaluation["warnings"].append(f"Missing {missing_count} data fields")
            
            # Calculate confidence based on data quality and consistency
            evaluation["confidence_score"] = (
                evaluation["consistency_score"] * 0.4 +
                evaluation["completeness_score"] * 0.4 +
                0.2  # Base confidence
            )
            
            # Check for clinical validity issues
            risk_factors = risk_assessment["risk_factors"]
            if len(risk_factors) == 0 and final_score > 50:
                evaluation["clinical_validity"] = "REVIEW"
                evaluation["warnings"].append("High risk score with no identified factors")
            
            if len(risk_factors) > 5 and final_score < 30:
                evaluation["clinical_validity"] = "REVIEW"
                evaluation["warnings"].append("Many risk factors but low risk score")
            
            # Determine overall quality
            avg_score = (
                evaluation["consistency_score"] +
                evaluation["confidence_score"] +
                evaluation["completeness_score"]
            ) / 3
            
            if avg_score >= 0.85:
                evaluation["overall_quality"] = "HIGH"
            elif avg_score >= 0.7:
                evaluation["overall_quality"] = "MEDIUM"
            else:
                evaluation["overall_quality"] = "LOW"
            
            self.obs.log_info(
                "evaluation_completed",
                agent=self.name,
                overall_quality=evaluation["overall_quality"],
                confidence=round(evaluation["confidence_score"], 2)
            )
            
            return evaluation


# =============================================================================
# Main Orchestrator
# =============================================================================

class ICURiskOrchestrator:
    """
    Main orchestrator that coordinates all agents in the
    ICU risk prediction pipeline.
    
    Implements:
    - Parallel execution of analyzer agents
    - Sequential execution of assessment pipeline
    - Session management for patient history
    - Comprehensive observability
    """
    
    def __init__(self, api_key: str = None):
        """Initialize the orchestrator with all sub-agents."""
        self.obs = ObservabilityManager("icu-guardian")
        self.session_service = InMemorySessionService()
        self.memory_bank = MemoryBank()
        
        # Initialize Gemini model if available
        self.model = None
        if GENAI_AVAILABLE and api_key and genai:
            try:
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel('gemini-2.0-flash')
            except Exception as e:
                print(f"Note: Could not initialize Gemini model ({e}). Running in simulation mode.")
        
        # Initialize all sub-agents
        self.data_processor = DataProcessorAgent(self.obs)
        self.vitals_analyzer = VitalsAnalyzerAgent(self.obs, self.model)
        self.lab_analyzer = LabAnalyzerAgent(self.obs, self.model)
        self.risk_assessor = RiskAssessmentAgent(self.obs, self.model)
        self.recommender = RecommendationAgent(self.obs, self.model)
        self.evaluator = EvaluationAgent(self.obs, self.model)
        
        self.obs.log_info("orchestrator_initialized", agents_count=6)
    
    async def predict_risk(
        self,
        patient_data: Dict[str, Any],
        session: PatientSession = None
    ) -> RiskPrediction:
        """
        Run the complete risk prediction pipeline.
        
        Args:
            patient_data: Dictionary containing patient vitals and labs
            session: Optional existing session for historical context
        
        Returns:
            RiskPrediction with risk score, level, factors, and recommendations
        """
        patient_id = patient_data.get("patient_id", "unknown")
        
        with self.obs.start_trace("predict_risk", patient_id=patient_id) as trace_id:
            
            start_time = datetime.utcnow()
            
            # Get or create session
            if session is None:
                session = self.session_service.get_or_create_session(
                    patient_id,
                    patient_data.get("demographics", {})
                )
            
            # Convert to PatientData object
            data = PatientData(
                patient_id=patient_id,
                timestamp=patient_data.get("timestamp", datetime.utcnow().isoformat()),
                vitals=patient_data.get("vitals", {}),
                labs=patient_data.get("labs", {}),
                demographics=patient_data.get("demographics", {}),
                history=patient_data.get("history", {})
            )
            
            # Step 1: Data Processing
            self.obs.log_agent_interaction("Orchestrator", "Data_Processor", "process_data")
            data_validation = await self.data_processor.process(data)
            
            normalized_vitals = data_validation["normalized_vitals"]
            normalized_labs = data_validation["normalized_labs"]
            
            # Step 2: Parallel Analysis (Vitals and Labs)
            self.obs.log_info("starting_parallel_analysis", patient_id=patient_id)
            
            vitals_task = self.vitals_analyzer.analyze(normalized_vitals, session)
            labs_task = self.lab_analyzer.analyze(normalized_labs, session)
            
            # Execute in parallel
            vitals_result, labs_result = await asyncio.gather(vitals_task, labs_task)
            
            # Step 3: Sequential Risk Assessment
            self.obs.log_agent_interaction("Orchestrator", "Risk_Assessment", "assess_risk")
            risk_assessment = await self.risk_assessor.assess(
                vitals_result, labs_result, session, self.memory_bank
            )
            
            # Step 4: Generate Recommendations
            self.obs.log_agent_interaction("Orchestrator", "Recommendation", "generate")
            recommendations = await self.recommender.generate(
                risk_assessment, vitals_result, labs_result
            )
            
            # Step 5: Evaluate Prediction
            self.obs.log_agent_interaction("Orchestrator", "Evaluation", "evaluate")
            evaluation = await self.evaluator.evaluate(
                risk_assessment, vitals_result, labs_result, data_validation
            )
            
            # Update session with current data
            session.add_vital_reading(VitalReading(
                timestamp=data.timestamp,
                heart_rate=normalized_vitals.get("heart_rate"),
                blood_pressure_systolic=normalized_vitals.get("systolic_bp"),
                blood_pressure_diastolic=normalized_vitals.get("diastolic_bp"),
                respiratory_rate=normalized_vitals.get("respiratory_rate"),
                oxygen_saturation=normalized_vitals.get("oxygen_saturation"),
                temperature=normalized_vitals.get("temperature"),
                gcs_score=normalized_vitals.get("gcs_score")
            ))
            
            session.add_lab_reading(LabReading(
                timestamp=data.timestamp,
                lactate=normalized_labs.get("lactate"),
                creatinine=normalized_labs.get("creatinine"),
                white_blood_cells=normalized_labs.get("white_blood_cells"),
                hemoglobin=normalized_labs.get("hemoglobin"),
                platelets=normalized_labs.get("platelets")
            ))
            
            session.add_risk_assessment(RiskAssessmentRecord(
                timestamp=data.timestamp,
                risk_score=risk_assessment["risk_score"],
                risk_level=risk_assessment["risk_level"],
                risk_factors=risk_assessment["risk_factors"],
                recommendations=recommendations,
                evaluation_score=evaluation["confidence_score"]
            ))
            
            # Update memory bank
            self.memory_bank.record_assessment_outcome(
                risk_factors=risk_assessment["risk_factors"],
                risk_score=risk_assessment["risk_score"],
                risk_level=risk_assessment["risk_level"]
            )
            
            # Calculate processing time
            end_time = datetime.utcnow()
            processing_time_ms = (end_time - start_time).total_seconds() * 1000
            
            # Log final assessment
            self.obs.log_risk_assessment(
                patient_id=patient_id,
                risk_score=risk_assessment["risk_score"],
                risk_level=risk_assessment["risk_level"],
                risk_factors=risk_assessment["risk_factors"],
                processing_time_ms=processing_time_ms
            )
            
            # Get EWS from vitals result
            ews_score = 0
            if "ews_result" in vitals_result.raw_data:
                ews_score = vitals_result.raw_data["ews_result"]["total_score"]
            
            # Create final prediction
            prediction = RiskPrediction(
                patient_id=patient_id,
                timestamp=data.timestamp,
                risk_score=risk_assessment["risk_score"],
                risk_level=risk_assessment["risk_level"],
                risk_factors=risk_assessment["risk_factors"],
                recommendations=recommendations,
                confidence=evaluation["confidence_score"],
                ews_score=ews_score,
                trend_analysis=vitals_result.raw_data.get("trend_analysis", {}),
                evaluation=evaluation,
                trace_id=trace_id
            )
            
            # Print trace tree
            self.obs.print_trace_tree(trace_id)
            
            return prediction
    
    def get_session(self, patient_id: str) -> Optional[PatientSession]:
        """Get session for a patient."""
        return self.session_service.get_session_by_patient(patient_id)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get observability metrics."""
        return self.obs.get_metrics_summary()


# =============================================================================
# Main Entry Point
# =============================================================================

async def main():
    """Demo the ICU Guardian system."""
    print("="*70)
    print("🏥 ICU Guardian - Demo")
    print("="*70)
    
    # Initialize orchestrator
    api_key = os.environ.get("GOOGLE_API_KEY")
    orchestrator = ICURiskOrchestrator(api_key=api_key)
    
    # Sample patient data - High risk patient
    high_risk_patient = {
        "patient_id": "P12345",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "demographics": {
            "age": 68,
            "gender": "M",
            "admission_reason": "Pneumonia with sepsis"
        },
        "vitals": {
            "heart_rate": 118,
            "blood_pressure_systolic": 82,
            "blood_pressure_diastolic": 52,
            "respiratory_rate": 26,
            "oxygen_saturation": 89,
            "temperature": 38.9,
            "gcs_score": 13
        },
        "labs": {
            "lactate": 4.8,
            "creatinine": 2.4,
            "white_blood_cells": 18.5,
            "hemoglobin": 9.2,
            "platelets": 85,
            "potassium": 5.8
        }
    }
    
    # Run prediction
    print("\n📋 Processing HIGH RISK Patient (P12345)...")
    print("-"*50)
    
    prediction = await orchestrator.predict_risk(high_risk_patient)
    
    # Display results
    print("\n" + "="*70)
    print("📊 RISK PREDICTION RESULTS")
    print("="*70)
    print(f"\n👤 Patient ID: {prediction.patient_id}")
    print(f"📅 Timestamp: {prediction.timestamp}")
    print(f"\n🎯 RISK SCORE: {prediction.risk_score}/100")
    
    # Risk level with color indicator
    level_indicators = {
        "CRITICAL": "🔴",
        "HIGH": "🟠",
        "MEDIUM": "🟡",
        "LOW": "🟢"
    }
    print(f"⚠️ RISK LEVEL: {level_indicators.get(prediction.risk_level, '⚪')} {prediction.risk_level}")
    print(f"📈 EWS Score: {prediction.ews_score}")
    print(f"🎯 Confidence: {prediction.confidence:.1%}")
    
    print(f"\n🔍 Risk Factors ({len(prediction.risk_factors)}):")
    for i, factor in enumerate(prediction.risk_factors[:8], 1):
        print(f"   {i}. {factor}")
    
    print(f"\n💊 Recommendations ({len(prediction.recommendations)}):")
    for i, rec in enumerate(prediction.recommendations[:8], 1):
        print(f"   {i}. {rec}")
    
    print(f"\n✅ Evaluation:")
    print(f"   - Consistency: {prediction.evaluation['consistency_score']:.1%}")
    print(f"   - Completeness: {prediction.evaluation['completeness_score']:.1%}")
    print(f"   - Overall Quality: {prediction.evaluation['overall_quality']}")
    
    if prediction.evaluation.get("warnings"):
        print(f"\n⚠️ Warnings:")
        for warning in prediction.evaluation["warnings"]:
            print(f"   - {warning}")
    
    print(f"\n🔗 Trace ID: {prediction.trace_id}")
    
    # Now test with a lower risk patient
    print("\n" + "="*70)
    print("\n📋 Processing LOWER RISK Patient (P67890)...")
    print("-"*50)
    
    lower_risk_patient = {
        "patient_id": "P67890",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "vitals": {
            "heart_rate": 82,
            "blood_pressure_systolic": 128,
            "blood_pressure_diastolic": 78,
            "respiratory_rate": 16,
            "oxygen_saturation": 97,
            "temperature": 37.2,
            "gcs_score": 15
        },
        "labs": {
            "lactate": 1.2,
            "creatinine": 1.0,
            "white_blood_cells": 8.5,
            "hemoglobin": 13.5,
            "platelets": 220
        }
    }
    
    prediction2 = await orchestrator.predict_risk(lower_risk_patient)
    
    print(f"\n👤 Patient ID: {prediction2.patient_id}")
    print(f"🎯 RISK SCORE: {prediction2.risk_score}/100")
    print(f"⚠️ RISK LEVEL: {level_indicators.get(prediction2.risk_level, '⚪')} {prediction2.risk_level}")
    print(f"📈 EWS Score: {prediction2.ews_score}")
    
    # Display metrics summary
    print("\n" + "="*70)
    print("📊 SYSTEM METRICS SUMMARY")
    print("="*70)
    
    metrics = orchestrator.get_metrics()
    print(f"\nTotal Predictions: {metrics['total_predictions']}")
    print(f"Average Latency: {metrics['avg_latency_ms']:.1f}ms")
    print(f"Average Risk Score: {metrics['avg_risk_score']:.1f}")
    print(f"Error Rate: {metrics['error_rate']:.1%}")
    
    print("\nAlerts by Level:")
    for level, count in metrics["alerts_by_level"].items():
        print(f"   {level}: {count}")
    
    print("\n" + "="*70)
    print("✅ Demo Complete!")
    print("="*70)


if __name__ == "__main__":
    asyncio.run(main())
