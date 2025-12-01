from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

app = Flask(__name__)

# Load and preprocess data
def load_data():
    df = pd.read_csv('crop_prediction.csv')
    
    # Encode categorical variables
    season_encoder = LabelEncoder()
    label_encoder = LabelEncoder()
    
    df['season_encoded'] = season_encoder.fit_transform(df['season'])
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    
    # Features and target
    X = df[['temperature', 'humidity', 'ph', 'water availability', 'season_encoded']]
    y = df['label_encoded']
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Save encoders and model
    joblib.dump(season_encoder, 'season_encoder.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    joblib.dump(model, 'model.pkl')
    
    return season_encoder, label_encoder, model

# Load encoders and model if they exist, otherwise train
if os.path.exists('season_encoder.pkl') and os.path.exists('label_encoder.pkl') and os.path.exists('model.pkl'):
    season_encoder = joblib.load('season_encoder.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    model = joblib.load('model.pkl')
else:
    season_encoder, label_encoder, model = load_data()

# Cultivation roadmaps for each crop
CULTIVATION_ROADMAPS = {
    'rice': {
        'title': 'Rice Cultivation Guide',
        'season': 'Rainy (Kharif)',
        'duration': '90-150 days',
        'steps': [
            {'phase': 'Land Preparation', 'duration': '1-2 weeks', 'tasks': [
                'Plow the field thoroughly',
                'Level the land properly',
                'Apply 10-15 tons of farmyard manure per hectare',
                'Prepare nursery bed for seedlings'
            ]},
            {'phase': 'Nursery & Transplanting', 'duration': '3-4 weeks', 'tasks': [
                'Soak seeds for 24 hours before sowing',
                'Transplant 25-30 day old seedlings',
                'Maintain 20x15 cm spacing between plants',
                'Keep 2-3 cm water depth during transplanting'
            ]},
            {'phase': 'Water Management', 'duration': 'Entire season', 'tasks': [
                'Maintain 2-5 cm water depth during vegetative stage',
                'Drain water 15 days before harvesting',
                'Ensure proper drainage system'
            ]},
            {'phase': 'Fertilizer Application', 'duration': 'At different stages', 'tasks': [
                'Apply 100-120 kg N, 60-80 kg P₂O₅, 40-60 kg K₂O per hectare',
                'Split nitrogen application: basal, tillering, panicle initiation',
                'Use zinc sulfate if deficiency appears'
            ]},
            {'phase': 'Weed Control', 'duration': 'First 6 weeks', 'tasks': [
                'Manual weeding 2-3 times',
                'Use recommended herbicides if needed',
                'Practice proper water management to suppress weeds'
            ]},
            {'phase': 'Harvesting', 'duration': '1-2 weeks', 'tasks': [
                'Harvest when 80-85% grains turn yellow',
                'Cut crops at ground level',
                'Thresh immediately after harvesting',
                'Dry grains to 12-14% moisture content'
            ]}
        ],
        'ideal_conditions': {
            'temperature': '20-35°C',
            'rainfall': '150-300 cm',
            'soil': 'Clay loam, alluvial soils with good water retention',
            'ph': '5.5-6.5'
        }
    },
    'maize': {
        'title': 'Maize Cultivation Guide',
        'season': 'Rainy (Kharif) / Winter (Rabi)',
        'duration': '90-100 days',
        'steps': [
            {'phase': 'Land Preparation', 'duration': '1 week', 'tasks': [
                'Deep plowing with soil turning plow',
                '2-3 harrowings and planking',
                'Apply 10-15 tons of well-decomposed FYM per hectare'
            ]},
            {'phase': 'Sowing', 'duration': '1 day', 'tasks': [
                'Use certified seeds (20-25 kg/ha)',
                'Sow at 2-3 cm depth',
                'Maintain 60x20 cm spacing',
                'Treat seeds with fungicides before sowing'
            ]},
            {'phase': 'Nutrient Management', 'duration': 'Growing period', 'tasks': [
                'Apply 120-150 kg N, 60-80 kg P₂O₅, 40-60 kg K₂O per hectare',
                'Split nitrogen application: basal, knee-high, tasseling',
                'Apply zinc sulfate 25 kg/ha if deficient'
            ]},
            {'phase': 'Water Management', 'duration': 'Critical stages', 'tasks': [
                'Irrigate immediately after sowing',
                'Critical stages: knee-high, flowering, grain filling',
                'Avoid waterlogging conditions'
            ]},
            {'phase': 'Weed Control', 'duration': 'First 45 days', 'tasks': [
                'Use Atrazine as pre-emergence herbicide',
                'One hand weeding at 25-30 days',
                'Inter-cultivation with wheel hoe'
            ]},
            {'phase': 'Harvesting', 'duration': '1 week', 'tasks': [
                'Harvest when grains are hard and shiny',
                'Moisture content should be 20-25%',
                'Dry cobs to 12-15% moisture before storage'
            ]}
        ],
        'ideal_conditions': {
            'temperature': '18-27°C',
            'rainfall': '60-110 cm',
            'soil': 'Well-drained loamy soils',
            'ph': '6.5-7.5'
        }
    },
    'wheat': {
        'title': 'Wheat Cultivation Guide',
        'season': 'Winter (Rabi)',
        'duration': '110-130 days',
        'steps': [
            {'phase': 'Land Preparation', 'duration': '2-3 weeks', 'tasks': [
                'One deep plowing with soil turning plow',
                '2-3 cross harrowings',
                'Planking to level the field',
                'Apply 10-15 tons FYM per hectare'
            ]},
            {'phase': 'Sowing', 'duration': 'Optimal period', 'tasks': [
                'Timely sowing (Nov 1-15 in North India)',
                'Use 100-125 kg seeds per hectare',
                'Row spacing: 20-22.5 cm',
                'Seed depth: 4-5 cm'
            ]},
            {'phase': 'Irrigation', 'duration': 'Critical stages', 'tasks': [
                'First irrigation: 20-25 days after sowing',
                'Critical stages: CRI, tillering, jointing, flowering, milk',
                'Total 4-6 irrigations depending on soil type'
            ]},
            {'phase': 'Nutrient Management', 'duration': 'Split application', 'tasks': [
                'Apply 120-150 kg N, 60-80 kg P₂O₅, 40-60 kg K₂O per hectare',
                'Split nitrogen: basal, first irrigation, flowering',
                'Apply zinc sulfate in zinc-deficient soils'
            ]},
            {'phase': 'Weed Control', 'duration': '30-45 DAS', 'tasks': [
                'Use Sulfosulfuron or Clodinafop for grassy weeds',
                'Use 2,4-D for broadleaf weeds',
                'One hand weeding if needed'
            ]},
            {'phase': 'Harvesting', 'duration': 'When fully ripe', 'tasks': [
                'Harvest when grains are hard and moisture 15-20%',
                'Use combine harvester or manual methods',
                'Dry grains to 12-14% moisture before storage',
                'Clean and grade before storage'
            ]}
        ],
        'ideal_conditions': {
            'temperature': '10-15°C (growing), 20-25°C (ripening)',
            'rainfall': '50-100 cm',
            'soil': 'Well-drained loamy and clay loam',
            'ph': '6.0-7.5'
        }
    },
    'cotton': {
        'title': 'Cotton Cultivation Guide',
        'season': 'Summer (Kharif)',
        'duration': '150-180 days',
        'steps': [
            {'phase': 'Land Preparation', 'duration': '2-3 weeks', 'tasks': [
                'Deep plowing in summer',
                '2-3 harrowings',
                'Apply 10-15 tons FYM per hectare',
                'Prepare ridges and furrows if needed'
            ]},
            {'phase': 'Sowing', 'duration': 'April-June', 'tasks': [
                'Use certified seeds (2-3 kg/ha for hybrids)',
                'Spacing: 90x60 cm or 120x60 cm',
                'Sow at 4-5 cm depth',
                'Treat seeds with recommended fungicides'
            ]},
            {'phase': 'Nutrient Management', 'duration': 'Split application', 'tasks': [
                'Apply 80-120 kg N, 40-60 kg P₂O₅, 40-60 kg K₂O per hectare',
                'Split nitrogen: basal, square formation, flowering, boll development',
                'Apply micronutrients based on soil test'
            ]},
            {'phase': 'Water Management', 'duration': 'Critical stages', 'tasks': [
                'Irrigate at 30-40% available soil moisture depletion',
                'Critical stages: flowering and boll development',
                'Avoid water stress during boll formation',
                'Drain excess water during heavy rains'
            ]},
            {'phase': 'Plant Protection', 'duration': 'Throughout growth', 'tasks': [
                'Monitor for bollworms, whiteflies, aphids',
                'Use IPM strategies',
                'Use recommended pesticides when needed',
                'Practice crop rotation'
            ]},
            {'phase': 'Harvesting', 'duration': 'Multiple pickings', 'tasks': [
                'Start picking when bolls fully open',
                '2-3 pickings at 15-day intervals',
                'Pick in morning hours',
                'Dry kapas before storage',
                'Grade and pack properly'
            ]}
        ],
        'ideal_conditions': {
            'temperature': '21-30°C',
            'rainfall': '50-100 cm',
            'soil': 'Black cotton soil, well-drained',
            'ph': '6.0-8.0'
        }
    }
}

# Add default roadmap for crops not in the dictionary
def get_default_roadmap(crop_name):
    return {
        'title': f'{crop_name.title()} Cultivation Guide',
        'season': 'Varies by region',
        'duration': '90-120 days',
        'steps': [
            {'phase': 'Land Preparation', 'duration': '1-2 weeks', 'tasks': [
                'Prepare field with proper plowing',
                'Apply organic manure',
                'Level the field'
            ]},
            {'phase': 'Sowing', 'duration': 'Optimal season', 'tasks': [
                'Use quality seeds',
                'Follow recommended spacing',
                'Sow at appropriate depth'
            ]},
            {'phase': 'Crop Management', 'duration': 'Growing period', 'tasks': [
                'Provide adequate irrigation',
                'Apply balanced fertilizers',
                'Control weeds and pests'
            ]},
            {'phase': 'Harvesting', 'duration': 'When mature', 'tasks': [
                'Harvest at proper maturity stage',
                'Handle produce carefully',
                'Dry and store properly'
            ]}
        ],
        'ideal_conditions': {
            'temperature': 'Varies by crop',
            'rainfall': 'Adequate moisture required',
            'soil': 'Well-drained fertile soil',
            'ph': 'Neutral to slightly acidic'
        }
    }

@app.route('/cp')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        ph = float(data['ph'])
        water_availability = float(data['water_availability'])
        season = data['season']
        
        # Encode season
        season_encoded = season_encoder.transform([season])[0]
        
        # Create feature array
        features = np.array([[temperature, humidity, ph, water_availability, season_encoded]])
        
        # Make prediction
        prediction_encoded = model.predict(features)[0]
        confidence = np.max(model.predict_proba(features)) * 100
        
        # Decode prediction
        crop = label_encoder.inverse_transform([prediction_encoded])[0]
        
        return jsonify({
            'success': True,
            'crop': crop,
            'confidence': round(confidence, 2),
            'user_input': {
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph,
                'water_availability': water_availability,
                'season': season
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/roadmap/<crop_name>')
def roadmap(crop_name):
    # Get roadmap for the crop
    roadmap_data = CULTIVATION_ROADMAPS.get(crop_name.lower())
    if not roadmap_data:
        roadmap_data = get_default_roadmap(crop_name)
    
    return render_template('roadmap.html', 
                         crop_name=crop_name, 
                         roadmap=roadmap_data)

@app.route('/season_info/<season>')
def season_info(season):
    info = {
        'rainy': 'Rainy season typically has high rainfall, ideal for crops like rice, maize, and pulses that require more water.',
        'winter': 'Winter season is cooler, suitable for crops like chickpeas, lentils, and other Rabi crops that thrive in colder temperatures.',
        'summer': 'Summer season is hot and dry, ideal for crops like watermelon, muskmelon, and cotton that can tolerate higher temperatures.',
        'spring': 'Spring season has moderate temperatures and is good for kidney beans and other crops that need a balanced climate.'
    }
    
    return jsonify({
        'season': season,
        'info': info.get(season, 'No information available for this season.')
    })

if __name__ == '__main__':
    app.run(debug=True)