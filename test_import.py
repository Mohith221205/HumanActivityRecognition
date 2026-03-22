import sys
try:
    import collect_data
    print("✅ collect_data.py imported successfully!")
    print(f"✅ KeypointSmoother class available: {hasattr(collect_data, 'KeypointSmoother')}")
    print(f"✅ extract_keypoint_features function available: {hasattr(collect_data, 'extract_keypoint_features')}")
except SyntaxError as e:
    print(f"❌ Syntax Error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)
