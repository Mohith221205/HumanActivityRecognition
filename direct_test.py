#!/usr/bin/env python3
import sys
import os

# Write to file directly
output = []

try:
    os.chdir('C:/Users/Sai Mohith/Desktop/mini project/HumanActivityRecognition')
    output.append("Step 1: Importing collect_data...")
    import collect_data
    output.append("✅ Import successful!")
    
    output.append("\nStep 2: Creating KeypointSmoother...")
    smoother = collect_data.KeypointSmoother()
    output.append(f"✅ Smoother created with threshold={smoother.confidence_threshold}")
    
    output.append("\n✅ ALL CHECKS PASSED - READY FOR COLLECTION")
    
except Exception as e:
    output.append(f"❌ ERROR: {type(e).__name__}: {e}")
    import traceback
    output.append("\nTraceback:")
    output.append(traceback.format_exc())

# Write output to file
with open('test_result.txt', 'w') as f:
    f.write('\n'.join(output))

# Also print
print('\n'.join(output))
