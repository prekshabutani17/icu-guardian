"""
Observability Module for ICU Guardian
=====================================
Provides logging, tracing, and metrics capabilities for monitoring
the multi-agent system performance and behavior.

Key Features:
- Structured logging with context
- Distributed tracing across agents
- Performance metrics collection
- Alert tracking and reporting
"""

import time
import uuid
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional, List
from dataclasses import dataclass, field, asdict
from contextlib import contextmanager
from functools import wraps
import sys

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


@dataclass
class TraceSpan:
    """Represents a single span in a distributed trace."""
    span_id: str
    trace_id: str
    parent_id: Optional[str]
    agent_name: str
    operation: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    status: str = "IN_PROGRESS"
    metadata: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    
    def complete(self, status: str = "SUCCESS"):
        """Mark the span as complete."""
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        self.status = status
    
    def add_event(self, name: str, attributes: Dict[str, Any] = None):
        """Add an event to the span."""
        self.events.append({
            "timestamp": datetime.utcnow().isoformat(),
            "name": name,
            "attributes": attributes or {}
        })


@dataclass
class Metrics:
    """Collects and stores performance metrics."""
    prediction_count: int = 0
    total_latency_ms: float = 0
    latencies: List[float] = field(default_factory=list)
    risk_scores: List[int] = field(default_factory=list)
    alerts_by_level: Dict[str, int] = field(default_factory=lambda: {
        "CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0
    })
    agent_latencies: Dict[str, List[float]] = field(default_factory=dict)
    errors: int = 0
    
    def record_prediction(self, latency_ms: float, risk_score: int, risk_level: str):
        """Record metrics for a prediction."""
        self.prediction_count += 1
        self.total_latency_ms += latency_ms
        self.latencies.append(latency_ms)
        self.risk_scores.append(risk_score)
        if risk_level in self.alerts_by_level:
            self.alerts_by_level[risk_level] += 1
    
    def record_agent_latency(self, agent_name: str, latency_ms: float):
        """Record latency for a specific agent."""
        if agent_name not in self.agent_latencies:
            self.agent_latencies[agent_name] = []
        self.agent_latencies[agent_name].append(latency_ms)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        def percentile(data: List[float], p: float) -> float:
            if not data:
                return 0
            sorted_data = sorted(data)
            idx = int(len(sorted_data) * p / 100)
            return sorted_data[min(idx, len(sorted_data) - 1)]
        
        return {
            "total_predictions": self.prediction_count,
            "avg_latency_ms": self.total_latency_ms / max(1, self.prediction_count),
            "p50_latency_ms": percentile(self.latencies, 50),
            "p95_latency_ms": percentile(self.latencies, 95),
            "p99_latency_ms": percentile(self.latencies, 99),
            "avg_risk_score": sum(self.risk_scores) / max(1, len(self.risk_scores)),
            "alerts_by_level": self.alerts_by_level,
            "error_rate": self.errors / max(1, self.prediction_count),
            "agent_avg_latencies": {
                agent: sum(lats) / len(lats) 
                for agent, lats in self.agent_latencies.items() if lats
            }
        }


class ObservabilityManager:
    """
    Central manager for all observability concerns.
    Provides logging, tracing, and metrics in a unified interface.
    """
    
    def __init__(self, service_name: str = "icu-guardian"):
        self.service_name = service_name
        self.logger = logging.getLogger(service_name)
        self.metrics = Metrics()
        self.active_traces: Dict[str, List[TraceSpan]] = {}
        self.current_trace_id: Optional[str] = None
        
    def generate_trace_id(self) -> str:
        """Generate a unique trace ID."""
        return str(uuid.uuid4())[:12]
    
    def generate_span_id(self) -> str:
        """Generate a unique span ID."""
        return str(uuid.uuid4())[:8]
    
    @contextmanager
    def start_trace(self, operation: str, patient_id: str = None):
        """Start a new trace for a prediction workflow."""
        trace_id = self.generate_trace_id()
        self.current_trace_id = trace_id
        self.active_traces[trace_id] = []
        
        start_time = time.time()
        
        self.log_info(
            "trace_started",
            trace_id=trace_id,
            operation=operation,
            patient_id=patient_id
        )
        
        try:
            yield trace_id
        finally:
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            self.log_info(
                "trace_completed",
                trace_id=trace_id,
                operation=operation,
                duration_ms=round(duration_ms, 2),
                span_count=len(self.active_traces.get(trace_id, []))
            )
            
            self.current_trace_id = None
    
    @contextmanager
    def start_span(self, agent_name: str, operation: str, parent_id: str = None):
        """Start a new span within the current trace."""
        trace_id = self.current_trace_id or self.generate_trace_id()
        span_id = self.generate_span_id()
        
        span = TraceSpan(
            span_id=span_id,
            trace_id=trace_id,
            parent_id=parent_id,
            agent_name=agent_name,
            operation=operation,
            start_time=time.time()
        )
        
        if trace_id in self.active_traces:
            self.active_traces[trace_id].append(span)
        
        self.log_debug(
            "span_started",
            trace_id=trace_id,
            span_id=span_id,
            agent=agent_name,
            operation=operation
        )
        
        try:
            yield span
            span.complete("SUCCESS")
        except Exception as e:
            span.complete("ERROR")
            span.metadata["error"] = str(e)
            self.metrics.errors += 1
            raise
        finally:
            self.metrics.record_agent_latency(agent_name, span.duration_ms)
            
            self.log_debug(
                "span_completed",
                trace_id=trace_id,
                span_id=span_id,
                agent=agent_name,
                duration_ms=round(span.duration_ms, 2),
                status=span.status
            )
    
    def log_info(self, event: str, **kwargs):
        """Log an info-level structured event."""
        self._log("INFO", event, **kwargs)
    
    def log_warning(self, event: str, **kwargs):
        """Log a warning-level structured event."""
        self._log("WARNING", event, **kwargs)
    
    def log_error(self, event: str, **kwargs):
        """Log an error-level structured event."""
        self._log("ERROR", event, **kwargs)
    
    def log_debug(self, event: str, **kwargs):
        """Log a debug-level structured event."""
        self._log("DEBUG", event, **kwargs)
    
    def _log(self, level: str, event: str, **kwargs):
        """Internal logging method that outputs structured JSON."""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level,
            "service": self.service_name,
            "event": event,
            **kwargs
        }
        
        if self.current_trace_id:
            log_entry["trace_id"] = self.current_trace_id
        
        # Format as JSON for structured logging
        log_message = json.dumps(log_entry, default=str)
        
        if level == "ERROR":
            self.logger.error(log_message)
        elif level == "WARNING":
            self.logger.warning(log_message)
        elif level == "DEBUG":
            self.logger.debug(log_message)
        else:
            self.logger.info(log_message)
    
    def log_risk_assessment(
        self,
        patient_id: str,
        risk_score: int,
        risk_level: str,
        risk_factors: List[str],
        processing_time_ms: float
    ):
        """Log a completed risk assessment with full details."""
        self.log_info(
            "risk_assessment_completed",
            patient_id=patient_id,
            risk_score=risk_score,
            risk_level=risk_level,
            risk_factors=risk_factors,
            processing_time_ms=round(processing_time_ms, 2)
        )
        
        # Record metrics
        self.metrics.record_prediction(processing_time_ms, risk_score, risk_level)
        
        # Log alerts for high-risk patients
        if risk_level in ["CRITICAL", "HIGH"]:
            self.log_warning(
                "high_risk_alert",
                patient_id=patient_id,
                risk_score=risk_score,
                risk_level=risk_level,
                alert_priority="IMMEDIATE" if risk_level == "CRITICAL" else "URGENT"
            )
    
    def log_agent_interaction(
        self,
        from_agent: str,
        to_agent: str,
        message_type: str,
        data_summary: str = None
    ):
        """Log inter-agent communication."""
        self.log_debug(
            "agent_interaction",
            from_agent=from_agent,
            to_agent=to_agent,
            message_type=message_type,
            data_summary=data_summary
        )
    
    def get_trace_summary(self, trace_id: str) -> Dict[str, Any]:
        """Get a summary of a completed trace."""
        spans = self.active_traces.get(trace_id, [])
        
        if not spans:
            return {"error": "Trace not found"}
        
        total_duration = sum(s.duration_ms or 0 for s in spans)
        
        return {
            "trace_id": trace_id,
            "total_spans": len(spans),
            "total_duration_ms": round(total_duration, 2),
            "spans": [
                {
                    "agent": s.agent_name,
                    "operation": s.operation,
                    "duration_ms": round(s.duration_ms or 0, 2),
                    "status": s.status
                }
                for s in spans
            ]
        }
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get a summary of all collected metrics."""
        return self.metrics.get_summary()
    
    def print_trace_tree(self, trace_id: str):
        """Print a visual representation of the trace."""
        spans = self.active_traces.get(trace_id, [])
        
        if not spans:
            print(f"Trace {trace_id} not found")
            return
        
        print(f"\n{'='*60}")
        print(f"Trace: {trace_id}")
        print(f"{'='*60}")
        
        for i, span in enumerate(spans):
            prefix = "├── " if i < len(spans) - 1 else "└── "
            duration = f"{span.duration_ms:.1f}ms" if span.duration_ms else "..."
            status_icon = "✓" if span.status == "SUCCESS" else "✗"
            print(f"{prefix}{span.agent_name}: {span.operation} [{duration}] {status_icon}")
        
        print(f"{'='*60}\n")


# Global observability instance
obs = ObservabilityManager()


def traced(agent_name: str):
    """Decorator to automatically trace agent method calls."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            operation = func.__name__
            with obs.start_span(agent_name, operation):
                return await func(*args, **kwargs)
        return wrapper
    return decorator


# Example usage and testing
if __name__ == "__main__":
    # Demonstration of observability features
    print("ICU Guardian - Observability Demo\n")
    
    with obs.start_trace("predict_risk", patient_id="P12345"):
        
        with obs.start_span("Orchestrator", "coordinate"):
            time.sleep(0.05)
            
            with obs.start_span("Data_Processor", "validate_data"):
                time.sleep(0.03)
            
            with obs.start_span("Vitals_Analyzer", "analyze_vitals"):
                time.sleep(0.08)
            
            with obs.start_span("Lab_Analyzer", "analyze_labs"):
                time.sleep(0.06)
            
            with obs.start_span("Risk_Assessment", "calculate_risk"):
                time.sleep(0.1)
            
            with obs.start_span("Recommendation", "generate_recommendations"):
                time.sleep(0.07)
            
            with obs.start_span("Evaluation", "evaluate_prediction"):
                time.sleep(0.04)
        
        obs.log_risk_assessment(
            patient_id="P12345",
            risk_score=78,
            risk_level="HIGH",
            risk_factors=["Elevated lactate", "Declining BP trend", "Tachycardia"],
            processing_time_ms=450
        )
    
    # Print trace tree
    obs.print_trace_tree(obs.current_trace_id or list(obs.active_traces.keys())[0])
    
    # Print metrics summary
    print("\nMetrics Summary:")
    print(json.dumps(obs.get_metrics_summary(), indent=2))
