"""
Custom Tools for ICU Guardian
==============================
Implements custom tools that agents can use for clinical calculations
and data analysis.

Tools Included:
- calculate_ews_tool: Computes Early Warning Score from vitals
- analyze_trends_tool: Detects deteriorating trends over time
- check_critical_values_tool: Flags values outside safe ranges
- search_protocols_tool: Retrieves relevant clinical protocols
"""

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    """Risk level classifications."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class EWSResult:
    """Result from Early Warning Score calculation."""
    total_score: int
    risk_level: str
    component_scores: Dict[str, int]
    abnormal_parameters: List[str]
    recommendations: List[str]


@dataclass
class TrendResult:
    """Result from trend analysis."""
    parameter: str
    trend_direction: str  # "improving", "stable", "deteriorating", "rapidly_deteriorating"
    change_percentage: float
    values: List[float]
    timestamps: List[str]
    concern_level: str


@dataclass
class CriticalValueResult:
    """Result from critical value check."""
    parameter: str
    value: float
    normal_range: Tuple[float, float]
    is_critical: bool
    severity: str  # "normal", "abnormal", "critical"
    clinical_significance: str


# =============================================================================
# TOOL 1: Early Warning Score Calculator
# =============================================================================

def calculate_ews_tool(
    heart_rate: int,
    systolic_bp: int,
    respiratory_rate: int,
    temperature: float,
    oxygen_saturation: float,
    consciousness_level: str = "Alert",  # Alert, Voice, Pain, Unresponsive
    supplemental_oxygen: bool = False
) -> EWSResult:
    """
    Calculate the National Early Warning Score (NEWS) from vital signs.
    
    This tool implements the NEWS2 scoring system used in UK hospitals
    to identify patients at risk of deterioration.
    
    Args:
        heart_rate: Heart rate in beats per minute
        systolic_bp: Systolic blood pressure in mmHg
        respiratory_rate: Respiratory rate per minute
        temperature: Body temperature in Celsius
        oxygen_saturation: SpO2 percentage
        consciousness_level: AVPU scale (Alert/Voice/Pain/Unresponsive)
        supplemental_oxygen: Whether patient is on supplemental O2
    
    Returns:
        EWSResult with total score, risk level, and recommendations
    """
    component_scores = {}
    abnormal_parameters = []
    recommendations = []
    
    # Respiratory Rate Score
    if respiratory_rate <= 8:
        component_scores["respiratory_rate"] = 3
        abnormal_parameters.append("Bradypnea (RR ≤8)")
    elif respiratory_rate <= 11:
        component_scores["respiratory_rate"] = 1
        abnormal_parameters.append("Low respiratory rate")
    elif respiratory_rate <= 20:
        component_scores["respiratory_rate"] = 0
    elif respiratory_rate <= 24:
        component_scores["respiratory_rate"] = 2
        abnormal_parameters.append("Tachypnea (RR 21-24)")
    else:
        component_scores["respiratory_rate"] = 3
        abnormal_parameters.append("Severe tachypnea (RR ≥25)")
        recommendations.append("Assess for respiratory distress")
    
    # Oxygen Saturation Score
    if oxygen_saturation <= 91:
        component_scores["oxygen_saturation"] = 3
        abnormal_parameters.append("Severe hypoxemia (SpO2 ≤91%)")
        recommendations.append("Immediate oxygen therapy assessment")
    elif oxygen_saturation <= 93:
        component_scores["oxygen_saturation"] = 2
        abnormal_parameters.append("Moderate hypoxemia (SpO2 92-93%)")
    elif oxygen_saturation <= 95:
        component_scores["oxygen_saturation"] = 1
        abnormal_parameters.append("Mild hypoxemia (SpO2 94-95%)")
    else:
        component_scores["oxygen_saturation"] = 0
    
    # Supplemental Oxygen Score
    component_scores["supplemental_oxygen"] = 2 if supplemental_oxygen else 0
    if supplemental_oxygen:
        abnormal_parameters.append("On supplemental oxygen")
    
    # Systolic Blood Pressure Score
    if systolic_bp <= 90:
        component_scores["systolic_bp"] = 3
        abnormal_parameters.append("Severe hypotension (SBP ≤90)")
        recommendations.append("Consider fluid resuscitation or vasopressors")
    elif systolic_bp <= 100:
        component_scores["systolic_bp"] = 2
        abnormal_parameters.append("Hypotension (SBP 91-100)")
    elif systolic_bp <= 110:
        component_scores["systolic_bp"] = 1
        abnormal_parameters.append("Low-normal BP (SBP 101-110)")
    elif systolic_bp <= 219:
        component_scores["systolic_bp"] = 0
    else:
        component_scores["systolic_bp"] = 3
        abnormal_parameters.append("Severe hypertension (SBP ≥220)")
        recommendations.append("Assess for hypertensive emergency")
    
    # Heart Rate Score
    if heart_rate <= 40:
        component_scores["heart_rate"] = 3
        abnormal_parameters.append("Severe bradycardia (HR ≤40)")
        recommendations.append("Assess cardiac rhythm")
    elif heart_rate <= 50:
        component_scores["heart_rate"] = 1
        abnormal_parameters.append("Bradycardia (HR 41-50)")
    elif heart_rate <= 90:
        component_scores["heart_rate"] = 0
    elif heart_rate <= 110:
        component_scores["heart_rate"] = 1
        abnormal_parameters.append("Mild tachycardia (HR 91-110)")
    elif heart_rate <= 130:
        component_scores["heart_rate"] = 2
        abnormal_parameters.append("Tachycardia (HR 111-130)")
    else:
        component_scores["heart_rate"] = 3
        abnormal_parameters.append("Severe tachycardia (HR ≥131)")
        recommendations.append("Investigate cause of tachycardia")
    
    # Temperature Score
    if temperature <= 35.0:
        component_scores["temperature"] = 3
        abnormal_parameters.append("Hypothermia (≤35.0°C)")
        recommendations.append("Active warming measures")
    elif temperature <= 36.0:
        component_scores["temperature"] = 1
        abnormal_parameters.append("Low temperature (35.1-36.0°C)")
    elif temperature <= 38.0:
        component_scores["temperature"] = 0
    elif temperature <= 39.0:
        component_scores["temperature"] = 1
        abnormal_parameters.append("Fever (38.1-39.0°C)")
    else:
        component_scores["temperature"] = 2
        abnormal_parameters.append("High fever (≥39.1°C)")
        recommendations.append("Investigate infection source")
    
    # Consciousness Level Score (AVPU)
    consciousness_scores = {
        "Alert": 0,
        "Voice": 3,
        "Pain": 3,
        "Unresponsive": 3
    }
    component_scores["consciousness"] = consciousness_scores.get(consciousness_level, 0)
    if consciousness_level != "Alert":
        abnormal_parameters.append(f"Altered consciousness ({consciousness_level})")
        recommendations.append("Neurological assessment required")
    
    # Calculate total score
    total_score = sum(component_scores.values())
    
    # Determine risk level based on NEWS2 guidelines
    if total_score >= 7:
        risk_level = "CRITICAL"
        recommendations.insert(0, "Emergency response - continuous monitoring required")
    elif total_score >= 5 or any(v >= 3 for v in component_scores.values()):
        risk_level = "HIGH"
        recommendations.insert(0, "Urgent clinical review required")
    elif total_score >= 3:
        risk_level = "MEDIUM"
        recommendations.insert(0, "Increased monitoring frequency recommended")
    else:
        risk_level = "LOW"
        if not recommendations:
            recommendations.append("Continue routine monitoring")
    
    return EWSResult(
        total_score=total_score,
        risk_level=risk_level,
        component_scores=component_scores,
        abnormal_parameters=abnormal_parameters,
        recommendations=recommendations
    )


# =============================================================================
# TOOL 2: Trend Analyzer
# =============================================================================

def analyze_trends_tool(
    parameter_name: str,
    values: List[float],
    timestamps: List[str],
    normal_range: Tuple[float, float] = None
) -> TrendResult:
    """
    Analyze trends in a physiological parameter over time.
    
    This tool detects deteriorating, stable, or improving trends
    in vital signs and lab values.
    
    Args:
        parameter_name: Name of the parameter being analyzed
        values: List of values in chronological order
        timestamps: Corresponding timestamps
        normal_range: Optional tuple of (min, max) normal values
    
    Returns:
        TrendResult with trend direction and clinical significance
    """
    if len(values) < 2:
        return TrendResult(
            parameter=parameter_name,
            trend_direction="insufficient_data",
            change_percentage=0.0,
            values=values,
            timestamps=timestamps,
            concern_level="unknown"
        )
    
    # Calculate change metrics
    first_value = values[0]
    last_value = values[-1]
    
    if first_value == 0:
        change_percentage = 100.0 if last_value != 0 else 0.0
    else:
        change_percentage = ((last_value - first_value) / abs(first_value)) * 100
    
    # Calculate rate of change (slope)
    n = len(values)
    avg_change_per_reading = (last_value - first_value) / (n - 1)
    
    # Determine trend direction
    threshold_rapid = 15  # 15% change is considered rapid
    threshold_change = 5   # 5% change is considered significant
    
    # Determine if direction is concerning based on parameter
    concerning_increase = parameter_name.lower() in [
        "heart_rate", "respiratory_rate", "lactate", "creatinine", 
        "white_blood_cells", "temperature", "potassium"
    ]
    concerning_decrease = parameter_name.lower() in [
        "blood_pressure", "systolic_bp", "diastolic_bp", "oxygen_saturation",
        "gcs_score", "hemoglobin", "platelets"
    ]
    
    if abs(change_percentage) < threshold_change:
        trend_direction = "stable"
        concern_level = "low"
    elif change_percentage > threshold_rapid:
        trend_direction = "rapidly_deteriorating" if concerning_increase else "rapidly_improving"
        concern_level = "high" if concerning_increase else "low"
    elif change_percentage > threshold_change:
        trend_direction = "deteriorating" if concerning_increase else "improving"
        concern_level = "medium" if concerning_increase else "low"
    elif change_percentage < -threshold_rapid:
        trend_direction = "rapidly_deteriorating" if concerning_decrease else "rapidly_improving"
        concern_level = "high" if concerning_decrease else "low"
    elif change_percentage < -threshold_change:
        trend_direction = "deteriorating" if concerning_decrease else "improving"
        concern_level = "medium" if concerning_decrease else "low"
    else:
        trend_direction = "stable"
        concern_level = "low"
    
    # Adjust concern level if values are outside normal range
    if normal_range:
        min_normal, max_normal = normal_range
        if last_value < min_normal or last_value > max_normal:
            if concern_level == "low":
                concern_level = "medium"
            elif concern_level == "medium":
                concern_level = "high"
    
    return TrendResult(
        parameter=parameter_name,
        trend_direction=trend_direction,
        change_percentage=round(change_percentage, 2),
        values=values,
        timestamps=timestamps,
        concern_level=concern_level
    )


# =============================================================================
# TOOL 3: Critical Value Checker
# =============================================================================

# Define normal ranges for common ICU parameters
NORMAL_RANGES = {
    # Vitals
    "heart_rate": (60, 100),
    "systolic_bp": (90, 140),
    "diastolic_bp": (60, 90),
    "respiratory_rate": (12, 20),
    "oxygen_saturation": (94, 100),
    "temperature": (36.1, 37.8),
    "gcs_score": (15, 15),
    
    # Labs
    "lactate": (0.5, 2.0),
    "creatinine": (0.6, 1.2),
    "white_blood_cells": (4.5, 11.0),
    "hemoglobin": (12.0, 17.5),
    "platelets": (150, 400),
    "potassium": (3.5, 5.0),
    "sodium": (136, 145),
    "bun": (7, 20),
    "glucose": (70, 140),
    "ph": (7.35, 7.45),
    "pco2": (35, 45),
    "bicarbonate": (22, 26)
}

# Critical thresholds (immediate danger)
CRITICAL_THRESHOLDS = {
    "heart_rate": (30, 150),
    "systolic_bp": (70, 200),
    "oxygen_saturation": (85, 100),
    "temperature": (34, 40),
    "gcs_score": (8, 15),
    "lactate": (0, 4.0),
    "potassium": (2.5, 6.5),
    "glucose": (40, 400),
    "ph": (7.2, 7.6)
}


def check_critical_values_tool(
    parameter_name: str,
    value: float
) -> CriticalValueResult:
    """
    Check if a value is within normal, abnormal, or critical range.
    
    This tool identifies clinically significant deviations from
    normal ranges and flags critical values requiring immediate attention.
    
    Args:
        parameter_name: Name of the parameter to check
        value: The value to evaluate
    
    Returns:
        CriticalValueResult with severity and clinical significance
    """
    param_lower = parameter_name.lower().replace(" ", "_")
    
    # Get ranges
    normal_range = NORMAL_RANGES.get(param_lower, (None, None))
    critical_range = CRITICAL_THRESHOLDS.get(param_lower, (None, None))
    
    if normal_range[0] is None:
        return CriticalValueResult(
            parameter=parameter_name,
            value=value,
            normal_range=(0, 0),
            is_critical=False,
            severity="unknown",
            clinical_significance=f"No reference range available for {parameter_name}"
        )
    
    min_normal, max_normal = normal_range
    
    # Check critical thresholds first
    if critical_range[0] is not None:
        min_critical, max_critical = critical_range
        if value < min_critical or value > max_critical:
            direction = "low" if value < min_critical else "high"
            return CriticalValueResult(
                parameter=parameter_name,
                value=value,
                normal_range=normal_range,
                is_critical=True,
                severity="critical",
                clinical_significance=f"CRITICAL: {parameter_name} is dangerously {direction} "
                                    f"({value} vs critical range {min_critical}-{max_critical}). "
                                    f"Immediate intervention required."
            )
    
    # Check normal range
    if value < min_normal:
        deviation = ((min_normal - value) / min_normal) * 100
        severity = "abnormal" if deviation < 20 else "severely_abnormal"
        return CriticalValueResult(
            parameter=parameter_name,
            value=value,
            normal_range=normal_range,
            is_critical=False,
            severity=severity,
            clinical_significance=f"{parameter_name} is below normal ({value} vs {min_normal}-{max_normal}). "
                                f"Deviation: {deviation:.1f}% below lower limit."
        )
    elif value > max_normal:
        deviation = ((value - max_normal) / max_normal) * 100
        severity = "abnormal" if deviation < 20 else "severely_abnormal"
        return CriticalValueResult(
            parameter=parameter_name,
            value=value,
            normal_range=normal_range,
            is_critical=False,
            severity=severity,
            clinical_significance=f"{parameter_name} is above normal ({value} vs {min_normal}-{max_normal}). "
                                f"Deviation: {deviation:.1f}% above upper limit."
        )
    else:
        return CriticalValueResult(
            parameter=parameter_name,
            value=value,
            normal_range=normal_range,
            is_critical=False,
            severity="normal",
            clinical_significance=f"{parameter_name} is within normal range."
        )


# =============================================================================
# TOOL 4: Clinical Protocol Search
# =============================================================================

# Embedded clinical protocols (in production, this would query a database)
CLINICAL_PROTOCOLS = {
    "sepsis": {
        "name": "Sepsis Management Protocol",
        "triggers": ["elevated lactate", "fever", "hypotension", "tachycardia"],
        "actions": [
            "Obtain blood cultures before antibiotics",
            "Administer broad-spectrum antibiotics within 1 hour",
            "Measure lactate level",
            "Administer 30 mL/kg crystalloid for hypotension or lactate ≥4",
            "Apply vasopressors if hypotensive after fluid resuscitation",
            "Reassess volume status and tissue perfusion",
            "Re-measure lactate if initial lactate elevated"
        ]
    },
    "respiratory_failure": {
        "name": "Acute Respiratory Failure Protocol",
        "triggers": ["low oxygen saturation", "tachypnea", "respiratory distress"],
        "actions": [
            "Ensure patent airway",
            "Apply supplemental oxygen to maintain SpO2 >94%",
            "Obtain arterial blood gas",
            "Consider non-invasive ventilation",
            "Prepare for possible intubation if worsening",
            "Order chest X-ray",
            "Assess for pneumonia, PE, CHF exacerbation"
        ]
    },
    "hypotension": {
        "name": "Hypotension Management Protocol",
        "triggers": ["low blood pressure", "hypotension", "shock"],
        "actions": [
            "Assess volume status",
            "Initiate fluid resuscitation with crystalloid",
            "Identify and treat underlying cause",
            "Consider vasopressor support if fluid-refractory",
            "Monitor urine output",
            "Obtain lactate level",
            "Consider central venous access"
        ]
    },
    "altered_mental_status": {
        "name": "Altered Mental Status Protocol",
        "triggers": ["decreased gcs", "confusion", "unresponsive", "altered consciousness"],
        "actions": [
            "Check blood glucose immediately",
            "Assess airway, breathing, circulation",
            "Consider naloxone if opioid overdose suspected",
            "Obtain CT head if trauma or stroke suspected",
            "Check basic metabolic panel",
            "Review medication list",
            "Consider toxic/metabolic workup"
        ]
    },
    "cardiac_arrhythmia": {
        "name": "Cardiac Arrhythmia Protocol",
        "triggers": ["tachycardia", "bradycardia", "irregular rhythm"],
        "actions": [
            "Obtain 12-lead ECG",
            "Assess hemodynamic stability",
            "If unstable, prepare for cardioversion/pacing",
            "Check electrolytes (K+, Mg2+, Ca2+)",
            "Review cardiac medications",
            "Continuous cardiac monitoring",
            "Cardiology consultation if complex"
        ]
    }
}


def search_protocols_tool(
    risk_factors: List[str],
    current_vitals: Dict[str, float] = None
) -> List[Dict[str, Any]]:
    """
    Search for relevant clinical protocols based on risk factors.
    
    This tool matches patient risk factors to evidence-based
    clinical protocols and returns recommended actions.
    
    Args:
        risk_factors: List of identified risk factors
        current_vitals: Optional current vital signs for context
    
    Returns:
        List of relevant protocols with recommended actions
    """
    relevant_protocols = []
    
    # Normalize risk factors for matching
    risk_factors_lower = [rf.lower() for rf in risk_factors]
    
    for protocol_key, protocol in CLINICAL_PROTOCOLS.items():
        # Check if any triggers match risk factors
        match_score = 0
        matched_triggers = []
        
        for trigger in protocol["triggers"]:
            for rf in risk_factors_lower:
                if trigger in rf or rf in trigger:
                    match_score += 1
                    matched_triggers.append(trigger)
                    break
        
        if match_score > 0:
            relevant_protocols.append({
                "protocol_name": protocol["name"],
                "relevance_score": match_score,
                "matched_triggers": matched_triggers,
                "recommended_actions": protocol["actions"],
                "priority": "HIGH" if match_score >= 2 else "MEDIUM"
            })
    
    # Sort by relevance score
    relevant_protocols.sort(key=lambda x: x["relevance_score"], reverse=True)
    
    return relevant_protocols


# =============================================================================
# Tool Registry for ADK
# =============================================================================

def get_tool_definitions() -> List[Dict[str, Any]]:
    """
    Get tool definitions in ADK-compatible format.
    
    Returns:
        List of tool definitions for agent configuration
    """
    return [
        {
            "name": "calculate_ews",
            "description": "Calculate the National Early Warning Score (NEWS) from vital signs to assess patient deterioration risk",
            "parameters": {
                "type": "object",
                "properties": {
                    "heart_rate": {"type": "integer", "description": "Heart rate in beats per minute"},
                    "systolic_bp": {"type": "integer", "description": "Systolic blood pressure in mmHg"},
                    "respiratory_rate": {"type": "integer", "description": "Respiratory rate per minute"},
                    "temperature": {"type": "number", "description": "Body temperature in Celsius"},
                    "oxygen_saturation": {"type": "number", "description": "SpO2 percentage"},
                    "consciousness_level": {"type": "string", "description": "AVPU scale: Alert, Voice, Pain, Unresponsive"},
                    "supplemental_oxygen": {"type": "boolean", "description": "Whether patient is on supplemental O2"}
                },
                "required": ["heart_rate", "systolic_bp", "respiratory_rate", "temperature", "oxygen_saturation"]
            }
        },
        {
            "name": "analyze_trends",
            "description": "Analyze trends in physiological parameters over time to detect deterioration",
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter_name": {"type": "string", "description": "Name of the parameter being analyzed"},
                    "values": {"type": "array", "items": {"type": "number"}, "description": "List of values in chronological order"},
                    "timestamps": {"type": "array", "items": {"type": "string"}, "description": "Corresponding timestamps"}
                },
                "required": ["parameter_name", "values", "timestamps"]
            }
        },
        {
            "name": "check_critical_values",
            "description": "Check if a lab value or vital sign is within normal, abnormal, or critical range",
            "parameters": {
                "type": "object",
                "properties": {
                    "parameter_name": {"type": "string", "description": "Name of the parameter to check"},
                    "value": {"type": "number", "description": "The value to evaluate"}
                },
                "required": ["parameter_name", "value"]
            }
        },
        {
            "name": "search_protocols",
            "description": "Search for relevant clinical protocols based on identified risk factors",
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_factors": {"type": "array", "items": {"type": "string"}, "description": "List of identified risk factors"}
                },
                "required": ["risk_factors"]
            }
        }
    ]


# Example usage and testing
if __name__ == "__main__":
    from dataclasses import asdict
    import json
    
    print("="*60)
    print("ICU Guardian - Custom Tools Demo")
    print("="*60)
    
    # Test EWS Calculator
    print("\n1. Early Warning Score Calculator")
    print("-" * 40)
    ews_result = calculate_ews_tool(
        heart_rate=112,
        systolic_bp=88,
        respiratory_rate=24,
        temperature=38.5,
        oxygen_saturation=92,
        consciousness_level="Alert",
        supplemental_oxygen=True
    )
    print(f"Total EWS Score: {ews_result.total_score}")
    print(f"Risk Level: {ews_result.risk_level}")
    print(f"Abnormal Parameters: {ews_result.abnormal_parameters}")
    print(f"Recommendations: {ews_result.recommendations}")
    
    # Test Trend Analyzer
    print("\n2. Trend Analyzer")
    print("-" * 40)
    trend_result = analyze_trends_tool(
        parameter_name="heart_rate",
        values=[85, 92, 98, 105, 112],
        timestamps=["T1", "T2", "T3", "T4", "T5"],
        normal_range=(60, 100)
    )
    print(f"Parameter: {trend_result.parameter}")
    print(f"Trend: {trend_result.trend_direction}")
    print(f"Change: {trend_result.change_percentage}%")
    print(f"Concern Level: {trend_result.concern_level}")
    
    # Test Critical Value Checker
    print("\n3. Critical Value Checker")
    print("-" * 40)
    critical_result = check_critical_values_tool("lactate", 4.5)
    print(f"Parameter: {critical_result.parameter}")
    print(f"Value: {critical_result.value}")
    print(f"Severity: {critical_result.severity}")
    print(f"Significance: {critical_result.clinical_significance}")
    
    # Test Protocol Search
    print("\n4. Clinical Protocol Search")
    print("-" * 40)
    protocols = search_protocols_tool(
        risk_factors=["Elevated lactate", "Hypotension", "Tachycardia", "Fever"]
    )
    for p in protocols[:2]:
        print(f"\nProtocol: {p['protocol_name']}")
        print(f"Priority: {p['priority']}")
        print(f"Matched: {p['matched_triggers']}")
        print(f"Actions: {p['recommended_actions'][:3]}...")
