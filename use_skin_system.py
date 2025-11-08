import os
from pathlib import Path
from PIL import Image
import torch
import pandas as pd
from transformers import ViTImageProcessor, ViTForImageClassification


class CompleteSkinProductSystem:
    def __init__(self, skin_model_path="./skin_type_model"):
        """
        Complete skin product recommendation system
        Uses your trained ViT model for skin type detection
        """
        # Load your trained skin type detection model
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        try:
            self.processor = ViTImageProcessor.from_pretrained(skin_model_path)
            self.model = ViTForImageClassification.from_pretrained(skin_model_path)
            self.model.to(self.device)
            self.model.eval()
            print("✓ Skin type detection model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Make sure the model path is correct")
            # Initialize as None if model fails to load
            self.processor = None
            self.model = None
        
        # Initialize product analyzer
        self.setup_product_analyzer()
        
        # Load and analyze products
        self.products_df = None
        
    def setup_product_analyzer(self):
        """Setup the product analysis components"""
        
        # Comprehensive skin type and concern markers
        self.skin_type_markers = {
            'oily': [
                'oil control', 'mattifying', 'oil-free', 'sebum control', 'shine control',
                'pore minimizing', 'pore', 'salicylic acid', 'niacinamide', 'zinc',
                'clay', 'charcoal', 'oil absorbing', 'matte', 'excess oil', 'combination',
                't-zone', 'blackhead', 'sebum', 'shine', 'mattify'
            ],
            'dry': [
                'hydrating', 'moisturizing', 'nourishing', 'dry skin', 'hydration',
                'moisture', 'hyaluronic acid', 'ceramide', 'glycerin', 'squalane',
                'shea butter', 'rich cream', 'intensive moisture', 'repair', 'barrier',
                'emollient', 'replenishing', 'ultra repair', 'deeply nourishing',
                'intensive hydration', 'moisture boost'
            ],
            'normal': [
                'normal skin', 'balanced', 'all skin types', 'universal', 'gentle',
                'daily use', 'maintenance', 'regular', 'suitable for all',
                'multi-purpose', 'everyday'
            ]
        }
        
        self.skin_concern_markers = {
            'acne': [
                'acne', 'blemish', 'spot treatment', 'blackhead', 'whitehead', 'breakout',
                'salicylic acid', 'benzoyl peroxide', 'tea tree', 'anti-blemish',
                'clear skin', 'spot', 'pimple', 'comedone'
            ],
            'anti_aging': [
                'anti-aging', 'anti-ageing', 'wrinkle', 'fine lines', 'firming', 'lifting',
                'retinol', 'peptide', 'collagen', 'elastin', 'youth', 'age defying',
                'age renewal', 'anti-wrinkle', 'line erasing', 'age repair'
            ],
            'brightening': [
                'brightening', 'vitamin c', 'radiance', 'glow', 'dark spot', 'pigmentation',
                'even tone', 'luminous', 'illuminating', 'whitening', 'spot correcting',
                'discoloration', 'tone perfecting'
            ],
            'sun_protection': [
                'spf', 'sunscreen', 'uv protection', 'sun protection', 'broad spectrum',
                'pa++', 'mineral sunscreen', 'chemical sunscreen', 'sun defense'
            ],
            'sensitive': [
                'sensitive', 'gentle', 'soothing', 'calming', 'hypoallergenic',
                'fragrance-free', 'unscented', 'dermatologist tested', 'allergy tested',
                'tolerance', 'ultra gentle'
            ],
            'redness': [
                'redness', 'rosacea', 'irritation', 'anti-redness', 'calming', 'soothing',
                'anti-irritation', 'redness relief'
            ]
        }
    
    def predict_skin_type_from_image(self, image_path):
        """
        Predict skin type from image using your trained model
        """
        if self.processor is None or self.model is None:
            print("Model not loaded properly")
            return None
            
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = predictions.argmax().item()
                confidence = predictions.max().item()
            
            # Get skin type label from your model's config
            skin_type = self.model.config.id2label[predicted_class_id]
            
            return {
                'skin_type': skin_type,
                'confidence': confidence,
                'all_probabilities': {
                    self.model.config.id2label[i]: prob.item() 
                    for i, prob in enumerate(predictions[0])
                }
            }
            
        except Exception as e:
            print(f"Error predicting skin type: {e}")
            return None
    
    def extract_product_markers(self, text, markers_dict):
        """Extract markers from product text"""
        text = text.lower()
        found_markers = {}
        
        for category, keywords in markers_dict.items():
            found_markers[category] = 0
            for keyword in keywords:
                if keyword.lower() in text:
                    found_markers[category] = 1
                    break
        
        return found_markers
    
    def analyze_product_database(self, csv_file_path):
        """
        Analyze the skincare products database
        """
        try:
            # Load products data
            df = pd.read_csv(csv_file_path)
            print(f"Loaded {len(df)} products from database")
            
            # Handle the column name correctly
            if 'clean_ingreds' in df.columns:
                ingredients_col = 'clean_ingreds'
            elif 'ingredients' in df.columns:
                ingredients_col = 'ingredients'
            else:
                print("Warning: No ingredients column found")
                ingredients_col = None
            
            # Create combined text for analysis
            if ingredients_col:
                df['combined_text'] = (
                    df['product_name'].fillna('') + ' ' + 
                    df[ingredients_col].fillna('') + ' ' +
                    df['product_type'].fillna('')
                ).str.lower()
            else:
                df['combined_text'] = (
                    df['product_name'].fillna('') + ' ' +
                    df['product_type'].fillna('')
                ).str.lower()
            
            # Analyze each product
            analyzed_products = []
            
            for idx, row in df.iterrows():
                # Extract skin type markers
                skin_type_markers = self.extract_product_markers(
                    row['combined_text'], self.skin_type_markers
                )
                
                # Extract concern markers
                concern_markers = self.extract_product_markers(
                    row['combined_text'], self.skin_concern_markers
                )
                
                # Create product analysis
                product_analysis = {
                    'product_name': row['product_name'],
                    'product_url': row['product_url'],
                    'product_type': row['product_type'],
                    'ingredients': row[ingredients_col] if ingredients_col else '',
                    'price': row['price'],
                    
                    # Skin type suitability (binary flags)
                    'suitable_oily': skin_type_markers.get('oily', 0),
                    'suitable_dry': skin_type_markers.get('dry', 0),
                    'suitable_normal': skin_type_markers.get('normal', 0),
                    
                    # Skin concerns (binary flags)
                    'treats_acne': concern_markers.get('acne', 0),
                    'anti_aging': concern_markers.get('anti_aging', 0),
                    'brightening': concern_markers.get('brightening', 0),
                    'sun_protection': concern_markers.get('sun_protection', 0),
                    'suitable_sensitive': concern_markers.get('sensitive', 0),
                    'reduces_redness': concern_markers.get('redness', 0),
                    
                    # Summary information
                    'skin_types_detected': [k for k, v in skin_type_markers.items() if v == 1],
                    'concerns_addressed': [k for k, v in concern_markers.items() if v == 1],
                    
                    # Confidence scores
                    'skin_type_match_count': sum(skin_type_markers.values()),
                    'concern_match_count': sum(concern_markers.values()),
                }
                
                analyzed_products.append(product_analysis)
            
            self.products_df = pd.DataFrame(analyzed_products)
            print(f"✓ Product analysis complete!")
            print(f"Products suitable for oily skin: {self.products_df['suitable_oily'].sum()}")
            print(f"Products suitable for dry skin: {self.products_df['suitable_dry'].sum()}")
            print(f"Products suitable for normal skin: {self.products_df['suitable_normal'].sum()}")
            
            return self.products_df
            
        except Exception as e:
            print(f"Error analyzing products: {e}")
            return None
    
    def recommend_products_for_skin_type(self, skin_type, concerns=None, max_price=None, top_n=10):
        """
        Recommend products based on detected skin type
        """
        if self.products_df is None:
            print("Please analyze products database first!")
            return pd.DataFrame()
        
        # Map skin type to column
        skin_type_map = {
            'oily': 'suitable_oily',
            'dry': 'suitable_dry', 
            'normal': 'suitable_normal'
        }
        
        skin_type_lower = skin_type.lower()
        if skin_type_lower not in skin_type_map:
            print(f"Unknown skin type: {skin_type}")
            return pd.DataFrame()
        
        # Filter by skin type
        suitable_column = skin_type_map[skin_type_lower]
        filtered_df = self.products_df[self.products_df[suitable_column] == 1].copy()
        
        # Filter by concerns if specified
        if concerns:
            concern_columns = []
            for concern in concerns:
                if concern.lower() == 'acne':
                    concern_columns.append('treats_acne')
                elif concern.lower() in ['aging', 'anti_aging']:
                    concern_columns.append('anti_aging')
                elif concern.lower() == 'brightening':
                    concern_columns.append('brightening')
                elif concern.lower() in ['sun', 'sun_protection']:
                    concern_columns.append('sun_protection')
                elif concern.lower() == 'sensitive':
                    concern_columns.append('suitable_sensitive')
                elif concern.lower() == 'redness':
                    concern_columns.append('reduces_redness')
            
            if concern_columns:
                concern_filter = filtered_df[concern_columns].sum(axis=1) > 0
                filtered_df = filtered_df[concern_filter]
        
        # Filter by price if specified
        if max_price:
            try:
                price_values = filtered_df['price'].str.replace('£', '').astype(float)
                filtered_df = filtered_df[price_values <= max_price]
            except:
                print("Warning: Could not filter by price")
        
        # Sort by relevance (number of matching criteria)
        filtered_df['total_relevance'] = (
            filtered_df['skin_type_match_count'] + 
            filtered_df['concern_match_count']
        )
        
        filtered_df = filtered_df.sort_values(['total_relevance'], ascending=False)
        
        return filtered_df.head(top_n)
    
    def get_complete_recommendation(self, image_path, concerns=None, max_price=None, top_n=5):
        """
        Complete pipeline: detect skin type from image and recommend products
        """
        print("🔍 Detecting skin type from image...")
        
        # Step 1: Detect skin type
        skin_prediction = self.predict_skin_type_from_image(image_path)
        
        if skin_prediction is None:
            print("❌ Failed to detect skin type")
            return None
        
        detected_skin_type = skin_prediction['skin_type']
        confidence = skin_prediction['confidence']
        
        print(f"✅ Detected skin type: {detected_skin_type} (confidence: {confidence:.2%})")
        print(f"📊 All probabilities: {skin_prediction['all_probabilities']}")
        
        # Step 2: Get product recommendations
        print(f"\n🛍️ Finding products for {detected_skin_type} skin...")
        
        recommendations = self.recommend_products_for_skin_type(
            skin_type=detected_skin_type,
            concerns=concerns,
            max_price=max_price,
            top_n=top_n
        )
        
        if recommendations.empty:
            print("❌ No suitable products found")
            return None
        
        print(f"✅ Found {len(recommendations)} product recommendations")
        
        return {
            'skin_prediction': skin_prediction,
            'recommendations': recommendations,
            'search_criteria': {
                'concerns': concerns,
                'max_price': max_price,
                'top_n': top_n
            }
        }
    
    def display_recommendations(self, result):
        """Display recommendations in a nice format"""
        if result is None:
            return
        
        skin_type = result['skin_prediction']['skin_type']
        confidence = result['skin_prediction']['confidence']
        recommendations = result['recommendations']
        
        print(f"\n" + "="*80)
        print(f"🎯 PERSONALIZED SKINCARE RECOMMENDATIONS")
        print(f"="*80)
        print(f"👤 Detected Skin Type: {skin_type.upper()} (Confidence: {confidence:.1%})")
        
        if result['search_criteria']['concerns']:
            print(f"🎯 Targeting concerns: {', '.join(result['search_criteria']['concerns'])}")
        
        if result['search_criteria']['max_price']:
            print(f"💰 Budget: Under £{result['search_criteria']['max_price']}")
        
        print(f"\n📋 TOP {len(recommendations)} RECOMMENDED PRODUCTS:")
        print("-" * 80)
        
        for idx, (_, product) in enumerate(recommendations.iterrows(), 1):
            print(f"\n{idx}. {product['product_name']}")
            print(f"   💰 Price: {product['price']}")
            print(f"   🏷️ Type: {product['product_type']}")
            
            # Show what makes this product suitable
            reasons = []
            if product['suitable_oily'] and skin_type.lower() == 'oily':
                reasons.append("suitable for oily skin")
            if product['suitable_dry'] and skin_type.lower() == 'dry':
                reasons.append("suitable for dry skin")
            if product['suitable_normal'] and skin_type.lower() == 'normal':
                reasons.append("suitable for normal skin")
            
            concerns_addressed = []
            if product['treats_acne']:
                concerns_addressed.append("treats acne")
            if product['anti_aging']:
                concerns_addressed.append("anti-aging")
            if product['brightening']:
                concerns_addressed.append("brightening")
            if product['sun_protection']:
                concerns_addressed.append("sun protection")
            if product['suitable_sensitive']:
                concerns_addressed.append("gentle/sensitive")
            if product['reduces_redness']:
                concerns_addressed.append("reduces redness")
            
            if reasons or concerns_addressed:
                print(f"   ✨ Why recommended: {', '.join(reasons + concerns_addressed)}")
            
            print(f"   🔗 Link: {product['product_url']}")
    
    def save_analysis(self, filename="skincare_analysis.csv"):
        """Save the analyzed products to CSV"""
        if self.products_df is not None:
            self.products_df.to_csv(filename, index=False)
            print(f"✅ Analysis saved to {filename}")

def image_only_recommendation():
    """Pure image-based skin product recommendation with better diagnostics"""
    
    print("🚀 Loading AI Skin Analysis System...")
    print("="*60)
    
    # Initialize the system
    system = CompleteSkinProductSystem()
    
    # Analyze products database
    print("📊 Analyzing skincare products database...")
    system.analyze_product_database('skincare_products.xls')
    
    print("\n🖼️ IMAGE-BASED SKIN TYPE DETECTION & PRODUCT RECOMMENDATIONS")
    print("="*70)
    
    # Test with actual image from your dataset
    image_path = 'Oily-Dry-Skin-Types/valid/oily/oily_0d3eaf25374b3572d903_jpg.rf.fec39bf4db9f15f0b59114c220e5cbb9.jpg'
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        print("🔍 Looking for alternative oily skin images...")
        
        # Find any oily image
        oily_dir = Path('Oily-Dry-Skin-Types/valid/oily/')
        if oily_dir.exists():
            oily_images = list(oily_dir.glob('*.jpg'))
            if oily_images:
                image_path = str(oily_images[0])
                print(f"✅ Using: {image_path}")
            else:
                print("❌ No oily images found!")
                return
        else:
            print("❌ Oily directory not found!")
            return
    
    print(f"📸 Analyzing image: {os.path.basename(image_path)}")
    print(f"🎯 Expected: OILY (from folder name)")
    print("🔍 Detecting skin type...")
    
    # Get complete recommendation using ONLY the image
    result = system.get_complete_recommendation(
        image_path=image_path,
        top_n=5
    )
    
    if result:
        # Extract information
        detected_skin_type = result['skin_prediction']['skin_type']
        confidence = result['skin_prediction']['confidence']
        all_probabilities = result['skin_prediction']['all_probabilities']
        recommendations = result['recommendations']
        
        # Check if prediction is correct
        expected_type = "oily"
        is_correct = detected_skin_type.lower() == expected_type.lower()
        accuracy_status = "✅ CORRECT" if is_correct else "❌ INCORRECT"
        
        # Display skin type detection results
        print(f"\n🎯 SKIN TYPE ANALYSIS RESULTS:")
        print("="*40)
        print(f"🎯 Expected: {expected_type.upper()}")
        print(f"🔍 Detected: {detected_skin_type.upper()} {accuracy_status}")
        print(f"📈 Confidence: {confidence:.1%}")
        
        # Show warning if confidence is low
        if confidence < 0.6:
            print("⚠️  Low confidence - model is uncertain!")
        elif confidence < 0.8:
            print("⚠️  Moderate confidence - results may vary")
        else:
            print("✅ High confidence - reliable prediction")
        
        print(f"\n📊 All Predictions (sorted by probability):")
        sorted_probs = sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)
        for skin_type, prob in sorted_probs:
            bar = "█" * int(prob * 20)  # Visual bar
            marker = "👑" if skin_type == detected_skin_type else "  "
            print(f"   {marker} {skin_type:8}: {prob:5.1%} {bar}")
        
        # Show margin between top predictions
        if len(sorted_probs) >= 2:
            top_prob = sorted_probs[0][1]
            second_prob = sorted_probs[1][1]
            margin = top_prob - second_prob
            print(f"\n📏 Prediction margin: {margin:.1%}")
            if margin < 0.2:
                print("⚠️  Close call - predictions are similar!")
        
        # Display product recommendations
        print(f"\n🛍️ RECOMMENDED SKINCARE PRODUCTS")
        print(f"Based on detected {detected_skin_type} skin type:")
        print("="*50)
        
        if recommendations.empty:
            print("❌ No specific products found for this skin type")
            print("🔄 Trying to get general products...")
            
            # Try to get any products
            general_recs = system.recommend_products_for_skin_type(
                skin_type=detected_skin_type,
                top_n=5
            )
            
            if not general_recs.empty:
                recommendations = general_recs
                print("✅ Found general products:")
            else:
                print("❌ No products available")
                return
        
        for i, (_, product) in enumerate(recommendations.iterrows(), 1):
            print(f"\n{i}. {product['product_name']}")
            print(f"   💰 Price: {product['price']}")
            print(f"   🏷️ Type: {product['product_type']}")
            
            # Show why it's recommended
            reasons = []
            if product['suitable_oily'] and detected_skin_type.lower() == 'oily':
                reasons.append("✓ Formulated for oily skin")
            elif product['suitable_dry'] and detected_skin_type.lower() == 'dry':
                reasons.append("✓ Formulated for dry skin")
            elif product['suitable_normal'] and detected_skin_type.lower() == 'normal':
                reasons.append("✓ Formulated for normal skin")
            else:
                reasons.append("✓ Suitable for all skin types")
            
            # Additional benefits
            benefits = []
            if product['treats_acne']: benefits.append("Acne treatment")
            if product['anti_aging']: benefits.append("Anti-aging")
            if product['brightening']: benefits.append("Brightening")
            if product['sun_protection']: benefits.append("Sun protection")
            if product['suitable_sensitive']: benefits.append("Gentle formula")
            if product['reduces_redness']: benefits.append("Reduces redness")
            
            if reasons:
                print(f"   {reasons[0]}")
            if benefits:
                print(f"   🎁 Extra benefits: {', '.join(benefits)}")
            
            print(f"   🔗 Buy here: {product['product_url']}")
        
        print(f"\n" + "="*70)
        print(f"🎉 Analysis complete! Found {len(recommendations)} products for {detected_skin_type} skin")
        
        # Summary
        if is_correct:
            print("✅ Model prediction was CORRECT!")
        else:
            print("❌ Model prediction was INCORRECT!")
            print(f"   This might be due to:")
            print(f"   • Image quality or lighting")
            print(f"   • Edge case that's hard to classify")
            print(f"   • Model uncertainty (confidence: {confidence:.1%})")
        
        print("="*70)
        
    else:
        print("❌ Failed to analyze image or get recommendations")
        print("Please check if the image path is correct and the model is loaded properly")

def test_multiple_images():
    """Test with multiple images to show accuracy across different skin types"""
    
    print("\n🧪 TESTING WITH MULTIPLE IMAGES:")
    print("="*50)
    
    system = CompleteSkinProductSystem()
    system.analyze_product_database('analyzed_skincare_products.csv')
    
    # Find test images from each category
    test_images = []
    
    for skin_type in ['oily', 'dry', 'normal']:
        skin_dir = Path(f'Oily-Dry-Skin-Types/valid/{skin_type}/')
        if skin_dir.exists():
            images = list(skin_dir.glob('*.jpg'))[:2]  # Take first 2 images
            for img in images:
                test_images.append((str(img), skin_type))
    
    print(f"Found {len(test_images)} test images")
    
    correct_predictions = 0
    total_predictions = 0
    
    for image_path, expected_type in test_images:
        print(f"\n📸 Testing: {os.path.basename(image_path)}")
        print(f"🎯 Expected: {expected_type}")
        
        result = system.get_complete_recommendation(
            image_path=image_path,
            top_n=3
        )
        
        if result:
            detected = result['skin_prediction']['skin_type']
            confidence = result['skin_prediction']['confidence']
            
            # Check accuracy
            is_correct = detected.lower() == expected_type.lower()
            if is_correct:
                correct_predictions += 1
            total_predictions += 1
            
            status = "✅ CORRECT" if is_correct else "❌ INCORRECT"
            
            print(f"🔍 Detected: {detected} ({confidence:.1%}) {status}")
            
            # Show top probabilities for incorrect predictions
            if not is_correct:
                all_probs = result['skin_prediction']['all_probabilities']
                print("   Probabilities:")
                for skin_type, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                    print(f"     {skin_type}: {prob:.1%}")
            
            # Show top 2 recommendations
            recommendations = result['recommendations']
            print("🛍️ Top recommendations:")
            for i, (_, product) in enumerate(recommendations.head(2).iterrows(), 1):
                print(f"   {i}. {product['product_name']} - {product['price']}")
        else:
            print("❌ Failed to process")
        
        print("-" * 30)
    
    # Show overall accuracy
    if total_predictions > 0:
        accuracy = correct_predictions / total_predictions
        print(f"\n📊 OVERALL TEST ACCURACY: {accuracy:.1%} ({correct_predictions}/{total_predictions})")

def test_specific_problematic_image():
    """Test the specific image that was giving wrong results"""
    
    print("\n🔍 TESTING SPECIFIC PROBLEMATIC IMAGE:")
    print("="*50)
    
    system = CompleteSkinProductSystem()
    
    # The specific image path from your original code
    problematic_image = 'Oily-Dry-Skin-Types/valid/oily/oily_0d3eaf25374b3572d903_jpg.rf.fec39bf4db9f15f0b59114c220e5cbb9.jpg'
    
    if os.path.exists(problematic_image):
        print(f"📸 Testing: {problematic_image}")
        
        prediction = system.predict_skin_type_from_image(problematic_image)
        
        if prediction:
            detected = prediction['skin_type']
            confidence = prediction['confidence']
            
            print(f"🎯 Expected: oily")
            print(f"🔍 Detected: {detected}")
            print(f"📈 Confidence: {confidence:.1%}")
            
            print("\n📊 All probabilities:")
            for skin_type, prob in prediction['all_probabilities'].items():
                print(f"   {skin_type}: {prob:.1%}")
            
            if detected.lower() != 'oily':
                print(f"\n❌ This specific image is being misclassified!")
                print(f"   This could be an edge case or challenging image")
                print(f"   Your model has 88.89% accuracy overall, so this is expected occasionally")
        else:
            print("❌ Failed to process image")
    else:
        print(f"❌ Image not found: {problematic_image}")

if __name__ == "__main__":
    # Run image-only recommendation with improved diagnostics
    image_only_recommendation()
    