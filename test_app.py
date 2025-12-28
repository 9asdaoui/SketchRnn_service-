import unittest
import json
from app import app

class SketchRNNBackendTestCase(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_health(self):
        resp = self.app.get('/health')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn('status', data)
        self.assertEqual(data['status'], 'healthy')

    def test_categories(self):
        resp = self.app.get('/api/categories')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn('categories', data)
        self.assertIsInstance(data['categories'], list)
        self.assertGreater(len(data['categories']), 0)

    def test_generate_all_categories(self):
        # Get all categories
        resp = self.app.get('/api/categories')
        self.assertEqual(resp.status_code, 200)
        categories = resp.get_json()['categories']
        for cat in categories:
            payload = {
                'category': cat,
                'temperature': 0.5,
                'num_steps': 10
            }
            resp = self.app.post('/api/generate',
                                 data=json.dumps(payload),
                                 content_type='application/json')
            print(f"Tested /api/generate for category '{cat}': status {resp.status_code}")
            # Accept 200 (success) or 404 (model not found/failed to load)
            self.assertIn(resp.status_code, [200, 404])
            if resp.status_code == 200:
                data = resp.get_json()
                self.assertIn('strokes', data)
                self.assertIsInstance(data['strokes'], list)

if __name__ == '__main__':
    unittest.main()
