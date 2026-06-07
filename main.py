"""
ReviewIQ Pro — FastAPI Backend
Modern SaaS Analytics Engine
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import io
from datetime import datetime

# Import analytics modules
from analytics.sentiment import analyze_reviews, SentimentResult
from analytics.issues import detect_issues, IssueAnalysis
from analytics.roi import calculate_roi, ROIAnalysis
from analytics.churn import calculate_churn_risk, ChurnRisk
from analytics.recommendations import generate_recommendations

# Initialize FastAPI app
app = FastAPI(
    title="ReviewIQ Pro API",
    description="Commercial-grade review analytics and insights engine",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# Data Models
# ═══════════════════════════════════════════════════════════════════════════════

class UploadResponse(BaseModel):
    success: bool
    message: str
    row_count: int

class AnalyticsRequest(BaseModel):
    monthly_orders: int = 500
    avg_order_value: float = 800.0
    niche: str = "Generic"

class DashboardMetrics(BaseModel):
    total_reviews: int
    positive_count: int
    negative_count: int
    neutral_count: int
    positive_pct: float
    negative_pct: float
    neutral_pct: float
    avg_polarity: float
    health_label: str
    health_color: str
    health_note: str

class ExecutiveSummaryResponse(BaseModel):
    metrics: DashboardMetrics
    top_issue: Optional[str]
    key_insight: str
    recommendation: str
    churn_risk: ChurnRisk
    roi: ROIAnalysis
    recommendations: List[str]

# ═══════════════════════════════════════════════════════════════════════════════
# API Routes
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "ReviewIQ Pro API"
    }

@app.post("/api/upload")
async def upload_reviews(file: UploadFile = File(...)):
    """
    Upload a CSV file with reviews.
    Expected columns: review, rating (optional), product (optional), date (optional)
    """
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be CSV format")
        
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        if 'review' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'review' column")
        
        # Store in session/memory (in production, use a proper database)
        return UploadResponse(
            success=True,
            message=f"Successfully uploaded {len(df)} reviews",
            row_count=len(df)
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/analyze")
async def analyze_dashboard(
    reviews: List[str],
    params: AnalyticsRequest = AnalyticsRequest()
):
    """
    Comprehensive dashboard analysis.
    Returns all metrics, insights, and recommendations.
    """
    try:
        # Sentiment analysis
        sentiment_result = analyze_reviews(reviews)
        
        # Issue detection
        issue_analysis = detect_issues(sentiment_result.df, sentiment_result.issue_df)
        
        # ROI calculation
        roi = calculate_roi(
            monthly_orders=params.monthly_orders,
            avg_order_value=params.avg_order_value,
            negative_rate=sentiment_result.negative_pct
        )
        
        # Churn risk
        churn = calculate_churn_risk(
            negative_rate=sentiment_result.negative_pct,
            avg_polarity=sentiment_result.avg_polarity,
            issue_count=len(issue_analysis.issues)
        )
        
        # Recommendations
        recommendations = generate_recommendations(
            issue_analysis=issue_analysis,
            roi=roi,
            churn=churn
        )
        
        # Metrics
        total = len(sentiment_result.df)
        pos_count = int((sentiment_result.df['Sentiment'] == 'Positive').sum())
        neg_count = int((sentiment_result.df['Sentiment'] == 'Negative').sum())
        neu_count = int((sentiment_result.df['Sentiment'] == 'Neutral').sum())
        
        health_label, health_color, health_note = get_health_status(sentiment_result.negative_pct)
        
        return ExecutiveSummaryResponse(
            metrics=DashboardMetrics(
                total_reviews=total,
                positive_count=pos_count,
                negative_count=neg_count,
                neutral_count=neu_count,
                positive_pct=round(pos_count / total * 100, 1) if total else 0,
                negative_pct=sentiment_result.negative_pct,
                neutral_pct=round(neu_count / total * 100, 1) if total else 0,
                avg_polarity=sentiment_result.avg_polarity,
                health_label=health_label,
                health_color=health_color,
                health_note=health_note
            ),
            top_issue=issue_analysis.issues[0]['name'] if issue_analysis.issues else None,
            key_insight=issue_analysis.key_insight,
            recommendation=issue_analysis.recommendation,
            churn_risk=churn,
            roi=roi,
            recommendations=recommendations
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sample-data")
async def get_sample_data():
    """Get sample review data for demo purposes."""
    sample = [
        {"review": "Great product, fast delivery!", "rating": 5, "product": "Shoes", "date": "2024-03-01"},
        {"review": "Poor quality, broke after one week.", "rating": 1, "product": "Phone Case", "date": "2024-03-02"},
        {"review": "Amazing service and support team!", "rating": 5, "product": "Shoes", "date": "2024-03-03"},
        {"review": "Delivery took too long, very delayed.", "rating": 2, "product": "Watch", "date": "2024-03-04"},
        {"review": "Perfect fit and excellent material!", "rating": 5, "product": "Shoes", "date": "2024-03-05"},
        {"review": "The case cracked within a week of use.", "rating": 1, "product": "Phone Case", "date": "2024-03-08"},
    ]
    return {"data": sample, "count": len(sample)}

def get_health_status(risk_pct):
    """Determine health status based on risk percentage."""
    if risk_pct >= 40:
        return "🔴 High Risk", "#FF5370", "Immediate action required."
    if risk_pct >= 20:
        return "🟡 Moderate Risk", "#FFC247", "Several issues need attention."
    return "🟢 Healthy", "#4EFFA0", "Good standing — maintain quality."

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "ReviewIQ Pro API",
        "docs": "/docs",
        "health": "/health"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
