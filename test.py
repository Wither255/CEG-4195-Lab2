from app import app

def test_health_endpoint():
    tester = app.test_client()
    response = tester.get("/health")
    assert response.status_code == 200
    assert response.json == {"status": "healthy"}