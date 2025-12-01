#!/usr/bin/env python3
"""
ICU Guardian - Main Entry Point
================================
Command-line interface for running the ICU Guardian system.

Usage:
    python main.py --demo                  # Run with sample data
    python main.py --input patient.json    # Run with custom data
    python main.py --interactive           # Interactive mode
"""

import asyncio
import argparse
import json
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.orchestrator import ICURiskOrchestrator, RiskPrediction


def print_banner():
    """Print application banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║    🏥  ICU GUARDIAN                                          ║
    ║                                                               ║
    ║    AI-Powered Patient Deterioration Prediction               ║
    ║    Multi-Agent System using Google Gemini                    ║
    ║                                                               ║
    ║    Agents for Good Track - Google GenAI Intensive Course     ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_prediction(prediction: RiskPrediction):
    """Pretty print a risk prediction."""
    level_colors = {
        "CRITICAL": "\033[91m",  # Red
        "HIGH": "\033[93m",      # Yellow
        "MEDIUM": "\033[94m",    # Blue
        "LOW": "\033[92m"        # Green
    }
    reset = "\033[0m"
    
    level_indicators = {
        "CRITICAL": "🔴",
        "HIGH": "🟠",
        "MEDIUM": "🟡",
        "LOW": "🟢"
    }
    
    color = level_colors.get(prediction.risk_level, "")
    indicator = level_indicators.get(prediction.risk_level, "⚪")
    
    print("\n" + "═"*60)
    print("📊 RISK PREDICTION RESULTS")
    print("═"*60)
    
    print(f"\n👤 Patient ID: {prediction.patient_id}")
    print(f"📅 Timestamp:  {prediction.timestamp}")
    
    print(f"\n{color}{'━'*40}{reset}")
    print(f"{color}  🎯 RISK SCORE: {prediction.risk_score}/100{reset}")
    print(f"{color}  ⚠️  RISK LEVEL: {indicator} {prediction.risk_level}{reset}")
    print(f"{color}{'━'*40}{reset}")
    
    print(f"\n📈 Early Warning Score (EWS): {prediction.ews_score}")
    print(f"🎯 Prediction Confidence: {prediction.confidence:.1%}")
    
    print(f"\n🔍 Identified Risk Factors ({len(prediction.risk_factors)}):")
    for i, factor in enumerate(prediction.risk_factors[:10], 1):
        print(f"   {i:2}. {factor}")
    
    print(f"\n💊 Clinical Recommendations ({len(prediction.recommendations)}):")
    for i, rec in enumerate(prediction.recommendations[:10], 1):
        # Highlight urgent recommendations
        if "CRITICAL" in rec or "urgent" in rec.lower():
            print(f"   {i:2}. \033[91m{rec}\033[0m")
        elif "HIGH" in rec or "Increase" in rec:
            print(f"   {i:2}. \033[93m{rec}\033[0m")
        else:
            print(f"   {i:2}. {rec}")
    
    print(f"\n✅ Evaluation Metrics:")
    print(f"   • Consistency Score:  {prediction.evaluation['consistency_score']:.1%}")
    print(f"   • Completeness Score: {prediction.evaluation['completeness_score']:.1%}")
    print(f"   • Clinical Validity:  {prediction.evaluation['clinical_validity']}")
    print(f"   • Overall Quality:    {prediction.evaluation['overall_quality']}")
    
    if prediction.evaluation.get("warnings"):
        print(f"\n⚠️  Quality Warnings:")
        for warning in prediction.evaluation["warnings"]:
            print(f"   • {warning}")
    
    print(f"\n🔗 Trace ID: {prediction.trace_id}")
    print("═"*60 + "\n")


def get_sample_patients():
    """Get sample patient data for demo."""
    return [
        {
            "patient_id": "DEMO-001",
            "description": "Septic Shock - Critical",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "demographics": {
                "age": 72,
                "gender": "F",
                "admission_reason": "Urosepsis"
            },
            "vitals": {
                "heart_rate": 128,
                "blood_pressure_systolic": 78,
                "blood_pressure_diastolic": 45,
                "respiratory_rate": 28,
                "oxygen_saturation": 88,
                "temperature": 39.2,
                "gcs_score": 12
            },
            "labs": {
                "lactate": 5.2,
                "creatinine": 2.8,
                "white_blood_cells": 22.5,
                "hemoglobin": 8.5,
                "platelets": 68,
                "potassium": 5.9
            }
        },
        {
            "patient_id": "DEMO-002",
            "description": "Respiratory Failure - High Risk",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "demographics": {
                "age": 65,
                "gender": "M",
                "admission_reason": "COPD Exacerbation"
            },
            "vitals": {
                "heart_rate": 105,
                "blood_pressure_systolic": 145,
                "blood_pressure_diastolic": 88,
                "respiratory_rate": 32,
                "oxygen_saturation": 86,
                "temperature": 37.8,
                "gcs_score": 14
            },
            "labs": {
                "lactate": 2.8,
                "creatinine": 1.4,
                "white_blood_cells": 14.2,
                "hemoglobin": 11.8,
                "platelets": 195
            }
        },
        {
            "patient_id": "DEMO-003",
            "description": "Post-Surgery - Medium Risk",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "demographics": {
                "age": 55,
                "gender": "M",
                "admission_reason": "Post-cardiac surgery"
            },
            "vitals": {
                "heart_rate": 92,
                "blood_pressure_systolic": 105,
                "blood_pressure_diastolic": 65,
                "respiratory_rate": 20,
                "oxygen_saturation": 94,
                "temperature": 37.5,
                "gcs_score": 15
            },
            "labs": {
                "lactate": 2.1,
                "creatinine": 1.2,
                "white_blood_cells": 11.5,
                "hemoglobin": 10.2,
                "platelets": 145
            }
        },
        {
            "patient_id": "DEMO-004",
            "description": "Stable Patient - Low Risk",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "demographics": {
                "age": 45,
                "gender": "F",
                "admission_reason": "Observation post-procedure"
            },
            "vitals": {
                "heart_rate": 76,
                "blood_pressure_systolic": 122,
                "blood_pressure_diastolic": 78,
                "respiratory_rate": 14,
                "oxygen_saturation": 99,
                "temperature": 36.8,
                "gcs_score": 15
            },
            "labs": {
                "lactate": 0.9,
                "creatinine": 0.8,
                "white_blood_cells": 7.2,
                "hemoglobin": 13.8,
                "platelets": 245
            }
        }
    ]


async def run_demo(orchestrator: ICURiskOrchestrator):
    """Run demo with sample patients."""
    patients = get_sample_patients()
    
    print("\n" + "="*60)
    print("🔬 RUNNING DEMO WITH SAMPLE PATIENTS")
    print("="*60)
    
    for i, patient in enumerate(patients, 1):
        print(f"\n{'─'*60}")
        print(f"📋 Patient {i}/{len(patients)}: {patient.get('description', 'Unknown')}")
        print(f"{'─'*60}")
        
        prediction = await orchestrator.predict_risk(patient)
        print_prediction(prediction)
        
        # Small delay between patients for readability
        await asyncio.sleep(0.5)
    
    # Print summary metrics
    print("\n" + "="*60)
    print("📊 DEMO SUMMARY METRICS")
    print("="*60)
    
    metrics = orchestrator.get_metrics()
    
    print(f"\n📈 Performance Metrics:")
    print(f"   • Total Predictions:    {metrics['total_predictions']}")
    print(f"   • Average Latency:      {metrics['avg_latency_ms']:.1f}ms")
    print(f"   • P50 Latency:          {metrics['p50_latency_ms']:.1f}ms")
    print(f"   • P95 Latency:          {metrics['p95_latency_ms']:.1f}ms")
    print(f"   • Average Risk Score:   {metrics['avg_risk_score']:.1f}")
    print(f"   • Error Rate:           {metrics['error_rate']:.1%}")
    
    print(f"\n📊 Alerts Distribution:")
    for level, count in metrics["alerts_by_level"].items():
        bar = "█" * count
        print(f"   • {level:10} : {bar} ({count})")
    
    print(f"\n⏱️  Agent Latencies (avg):")
    for agent, latency in sorted(metrics["agent_avg_latencies"].items()):
        print(f"   • {agent:20} : {latency:.1f}ms")


async def run_interactive(orchestrator: ICURiskOrchestrator):
    """Run in interactive mode."""
    print("\n🔄 Interactive Mode - Enter patient data manually")
    print("Type 'quit' to exit\n")
    
    while True:
        try:
            print("\n" + "─"*40)
            patient_id = input("Patient ID (or 'quit'): ").strip()
            
            if patient_id.lower() == 'quit':
                break
            
            print("\nEnter vital signs:")
            hr = int(input("  Heart Rate (bpm): "))
            sbp = int(input("  Systolic BP (mmHg): "))
            dbp = int(input("  Diastolic BP (mmHg): "))
            rr = int(input("  Respiratory Rate (/min): "))
            spo2 = float(input("  SpO2 (%): "))
            temp = float(input("  Temperature (°C): "))
            gcs = int(input("  GCS Score (3-15): "))
            
            print("\nEnter lab values (press Enter to skip):")
            lactate = input("  Lactate (mmol/L): ")
            creatinine = input("  Creatinine (mg/dL): ")
            wbc = input("  WBC (x10³/µL): ")
            hgb = input("  Hemoglobin (g/dL): ")
            plt = input("  Platelets (x10³/µL): ")
            
            patient_data = {
                "patient_id": patient_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "vitals": {
                    "heart_rate": hr,
                    "blood_pressure_systolic": sbp,
                    "blood_pressure_diastolic": dbp,
                    "respiratory_rate": rr,
                    "oxygen_saturation": spo2,
                    "temperature": temp,
                    "gcs_score": gcs
                },
                "labs": {
                    "lactate": float(lactate) if lactate else None,
                    "creatinine": float(creatinine) if creatinine else None,
                    "white_blood_cells": float(wbc) if wbc else None,
                    "hemoglobin": float(hgb) if hgb else None,
                    "platelets": int(plt) if plt else None
                }
            }
            
            print("\n⏳ Analyzing patient data...")
            prediction = await orchestrator.predict_risk(patient_data)
            print_prediction(prediction)
            
        except ValueError as e:
            print(f"\n❌ Invalid input: {e}")
        except KeyboardInterrupt:
            break
    
    print("\n👋 Goodbye!")


async def run_from_file(orchestrator: ICURiskOrchestrator, input_file: str):
    """Run prediction from JSON file."""
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
        
        # Handle both single patient and array of patients
        patients = data if isinstance(data, list) else [data]
        
        print(f"\n📂 Processing {len(patients)} patient(s) from {input_file}")
        
        for patient in patients:
            prediction = await orchestrator.predict_risk(patient)
            print_prediction(prediction)
    
    except FileNotFoundError:
        print(f"❌ Error: File not found: {input_file}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON in {input_file}: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="ICU Guardian - AI-Powered Patient Deterioration Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo                  Run with sample patients
  python main.py --input patient.json    Process patient from JSON file
  python main.py --interactive           Enter patient data manually
        """
    )
    
    parser.add_argument(
        '--demo', 
        action='store_true',
        help='Run demo with sample patient data'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        help='Path to JSON file containing patient data'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        default=os.environ.get('GOOGLE_API_KEY'),
        help='Google API key for Gemini (or set GOOGLE_API_KEY env var)'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Check for API key
    if args.api_key:
        print("✅ Google API Key configured")
    else:
        print("ℹ️  No API key - running in simulation mode")
    
    # Initialize orchestrator
    orchestrator = ICURiskOrchestrator(api_key=args.api_key)
    
    # Run appropriate mode
    if args.demo:
        asyncio.run(run_demo(orchestrator))
    elif args.input:
        asyncio.run(run_from_file(orchestrator, args.input))
    elif args.interactive:
        asyncio.run(run_interactive(orchestrator))
    else:
        # Default to demo
        print("\nℹ️  No mode specified, running demo...")
        asyncio.run(run_demo(orchestrator))


if __name__ == "__main__":
    main()
