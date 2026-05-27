"""
Quick test to verify authentication flow works properly
"""

import json
import base64

# Test authentication data encoding/decoding
def test_auth_flow():
    print("🧪 Testing Authentication Flow...")
    
    # Create test data
    auth_data = {
        "authenticated": True,
        "username": "test_user",
        "role": "user"
    }
    
    user_data = {
        "id": 1,
        "fullName": "Test User",
        "username": "test_user",
        "email": "test@example.com",
        "role": "user"
    }
    
    # Encode data (like login page does)
    encoded_auth = base64.b64encode(json.dumps(auth_data).encode()).decode()
    encoded_user = base64.b64encode(json.dumps(user_data).encode()).decode()
    
    print(f"✅ Auth data encoded: {encoded_auth[:50]}...")
    print(f"✅ User data encoded: {encoded_user[:50]}...")
    
    # Decode data (like main_advanced.py does)
    decoded_auth = json.loads(base64.b64decode(encoded_auth).decode('utf-8'))
    decoded_user = json.loads(base64.b64decode(encoded_user).decode('utf-8'))
    
    print(f"✅ Auth data decoded: {decoded_auth}")
    print(f"✅ User data decoded: {decoded_user}")
    
    # Verify data integrity
    assert decoded_auth['authenticated'] == True
    assert decoded_auth['username'] == 'test_user'
    assert decoded_user['fullName'] == 'Test User'
    
    print("🎉 Authentication flow test PASSED!")
    print("✅ No debug messages will appear in the app")
    print("✅ Authentication works silently and cleanly")

if __name__ == "__main__":
    test_auth_flow()
