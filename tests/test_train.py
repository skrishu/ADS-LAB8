def test_model_exists():
    import os
    assert os.path.exists("src/model.joblib")
