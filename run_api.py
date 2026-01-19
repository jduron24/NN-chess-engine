#!/usr/bin/env python3
"""
Simple script to run the FastAPI server.
Usage: python run_api.py
"""

import uvicorn

if __name__ == "__main__":
    print("Starting Chess AlphaZero API server...")
    print("API Documentation: http://localhost:8000/docs")
    print("API Root: http://localhost:8000/")
    print("\nPress Ctrl+C to stop the server\n")
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )
