import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
import json
import os
from scipy.stats import dirichlet, weibull_min
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ==================== GEOGRAPHIC DATA ====================

class Location(NamedTuple):
    """Stores location info"""
    name: str
    lat: float
    lon: float
    type: str  # 'port', 'inland_terminal', 'city'
    region: str  # 'north', 'center', 'south', 'lisbon_area'
    
# Portuguese locations with real coordinates
LOCATIONS = {
    # Ports
    'Porto de Leixões': Location('Porto de Leixões', 41.1837, -8.7036, 'port', 'north'),
    'Porto de Lisboa': Location('Porto de Lisboa', 38.7077, -9.1365, 'port', 'lisbon_area'),
    'Porto de Setúbal': Location('Porto de Setúbal', 38.5244, -8.8882, 'port', 'lisbon_area'),
    'Porto de Sines': Location('Porto de Sines', 37.9569, -8.8643, 'port', 'south'),
    'Porto de Aveiro': Location('Porto de Aveiro', 40.6443, -8.6455, 'port', 'center'),
    'Porto de Figueira da Foz': Location('Porto de Figueira da Foz', 40.1486, -8.8536, 'port', 'center'),
    
    # Inland terminals
    'Lisboa': Location('Lisboa', 38.7223, -9.1393, 'inland_terminal', 'lisbon_area'),
    'Porto': Location('Porto', 41.1579, -8.6291, 'inland_terminal', 'north'),
    'Coimbra': Location('Coimbra', 40.2033, -8.4103, 'inland_terminal', 'center'),
    'Évora': Location('Évora', 38.5714, -7.9093, 'inland_terminal', 'south'),
    'Braga': Location('Braga', 41.5454, -8.4265, 'inland_terminal', 'north'),
    'Faro': Location('Faro', 37.0194, -7.9322, 'inland_terminal', 'south'),
    'Viseu': Location('Viseu', 40.6566, -7.9124, 'inland_terminal', 'center'),
    'Guarda': Location('Guarda', 40.5364, -7.2683, 'inland_terminal', 'center'),
}

# Port-specific characteristics
PORT_CHARACTERISTICS = {
    'Porto de Sines': {
        'base_congestion': 0.65,
        'peak_hours': [9, 10, 14, 15],
        'container_capacity_teu': 2100000,
        'crane_count': 12,
        'specialization': ['container', 'bulk', 'lng']
    },
    'Porto de Leixões': {
        'base_congestion': 0.55,
        'peak_hours': [8, 9, 13, 14],
        'container_capacity_teu': 750000,
        'crane_count': 6,
        'specialization': ['container', 'ro-ro']
    },
    'Porto de Lisboa': {
        'base_congestion': 0.50,
        'peak_hours': [9, 10, 15, 16],
        'container_capacity_teu': 650000,
        'crane_count': 5,
        'specialization': ['container', 'cruise']
    },
    'Porto de Setúbal': {
        'base_congestion': 0.45,
        'peak_hours': [7, 8, 14, 15],
        'container_capacity_teu': 250000,
        'crane_count': 3,
        'specialization': ['ro-ro', 'bulk']
    },
    'Porto de Aveiro': {
        'base_congestion': 0.40,
        'peak_hours': [8, 9, 13, 14],
        'container_capacity_teu': 150000,
        'crane_count': 2,
        'specialization': ['bulk', 'general_cargo']
    },
    'Porto de Figueira da Foz': {
        'base_congestion': 0.35,
        'peak_hours': [9, 10, 14, 15],
        'container_capacity_teu': 100000,
        'crane_count': 2,
        'specialization': ['bulk', 'forest_products']
    }
}

# PT holidays 2023-2025
PORTUGUESE_HOLIDAYS = [
    # 2023
    datetime(2023, 1, 1),   # New Year
    datetime(2023, 4, 7),   # Good Friday
    datetime(2023, 4, 25),  # Freedom Day
    datetime(2023, 5, 1),   # Labor Day
    datetime(2023, 6, 10),  # Portugal Day
    datetime(2023, 6, 8),   # Corpus Christi
    datetime(2023, 8, 15),  # Assumption
    datetime(2023, 10, 5),  # Republic Day
    datetime(2023, 11, 1),  # All Saints
    datetime(2023, 12, 1),  # Restoration of Independence
    datetime(2023, 12, 8),  # Immaculate Conception
    datetime(2023, 12, 25), # Christmas
    # 2024
    datetime(2024, 1, 1),   # New Year
    datetime(2024, 3, 29),  # Good Friday
    datetime(2024, 4, 25),  # Freedom Day
    datetime(2024, 5, 1),   # Labor Day
    datetime(2024, 6, 10),  # Portugal Day
    datetime(2024, 5, 30),  # Corpus Christi
    datetime(2024, 8, 15),  # Assumption
    datetime(2024, 10, 5),  # Republic Day
    datetime(2024, 11, 1),  # All Saints
    datetime(2024, 12, 1),  # Restoration of Independence
    datetime(2024, 12, 8),  # Immaculate Conception
    datetime(2024, 12, 25), # Christmas
    # 2025
    datetime(2025, 1, 1),   # New Year
    datetime(2025, 4, 18),  # Good Friday
    datetime(2025, 4, 25),  # Freedom Day
    datetime(2025, 5, 1),   # Labor Day
    datetime(2025, 6, 10),  # Portugal Day
    datetime(2025, 6, 19),  # Corpus Christi
    datetime(2025, 8, 15),  # Assumption
    datetime(2025, 10, 5),  # Republic Day
    datetime(2025, 11, 1),  # All Saints
    datetime(2025, 12, 1),  # Restoration of Independence
    datetime(2025, 12, 8),  # Immaculate Conception
    datetime(2025, 12, 25), # Christmas
]

# ==================== VEHICLE/VESSEL CLASSES ====================

@dataclass
class VehicleClass:
    """Basic vehicle specs"""
    type: str
    subclass: str
    capacity_teu: int
    avg_speed_kmh: float
    speed_std: float
    fuel_consumption_base: float  # liters per 100km
    emission_class: str

VEHICLE_CLASSES = {
    'maritime': [
        VehicleClass('maritime', 'feeder', 1000, 33, 5, 2500, 'IMO_Tier_II'),
        VehicleClass('maritime', 'feeder_large', 2500, 35, 4, 3500, 'IMO_Tier_II'),
        VehicleClass('maritime', 'panamax', 5000, 40, 3, 6000, 'IMO_Tier_III'),
        VehicleClass('maritime', 'post_panamax', 8000, 42, 3, 8000, 'IMO_Tier_III'),
    ],
    'rail': [
        VehicleClass('rail', 'electric_standard', 80, 80, 10, 0, 'Electric'),
        VehicleClass('rail', 'electric_express', 60, 100, 8, 0, 'Electric'),
        VehicleClass('rail', 'diesel_freight', 100, 60, 12, 45, 'Stage_IIIB'),
    ],
    'road': [
        VehicleClass('road', 'truck_euro_v', 2, 80, 15, 32, 'EURO_V'),
        VehicleClass('road', 'truck_euro_vi', 2, 85, 12, 28, 'EURO_VI'),
        VehicleClass('road', 'truck_electric', 2, 75, 10, 0, 'Electric'),
    ]
}

# ==================== RARE EVENTS (REDUCED IMPACT) ====================

RARE_EVENTS = {
    'port_strike': {
        'probability_per_node': 0.003,  # Slightly increased for visibility
        'probability_global': 0.015,
        'impact': {'eta_multiplier': 1.5, 'cost_multiplier': 1.3}  # REDUCED from 3.0/2.5
    },
    'extreme_weather': {
        'probability_per_node': 0.004,
        'probability_global': 0.02,
        'impact': {'eta_multiplier': 1.4, 'cost_multiplier': 1.2}  # REDUCED
    },
    'equipment_failure': {
        'probability_per_node': 0.003,
        'probability_global': 0.015,
        'impact': {'eta_multiplier': 1.3, 'cost_multiplier': 1.25}  # REDUCED
    },
}

# ==================== MAIN CLASSES ====================

@dataclass
class TransportNode:
    """Transport node with data limitations"""
    node_id: str
    location: str
    specialization: str
    fleet_composition: Dict[str, List[VehicleClass]]
    data_quality_sensors: Dict[str, float]
    preferred_routes: List[Tuple[str, str]]
    distribution: Dict[str, float] = field(default_factory=dict)
    temporal_coverage: str = 'all'
    route_coverage_percent: float = 1.0
    rare_event_visibility: List[str] = field(default_factory=list)

@dataclass
class IntermodalLeg:
    """Single transport leg"""
    mode: str
    origin: str
    destination: str
    distance_km: float
    duration_hours: float
    vehicle_class: VehicleClass
    transfer_time_hours: float
    congestion_factor: float

# ==================== MAIN GENERATOR ====================

class PredictableFederatedDataGenerator:
    """
    Generates federated datasets with realistic logistics patterns.
    Each node has varying data characteristics and limitations.
    """
    
    def __init__(self, 
                 num_nodes: int = 6,
                 samples_per_node: int = 1050,
                 temporal_span_days: int = 365,
                 noise_level: float = 0.08,
                 seed: int = 42,
                 use_fl_metrics: bool = True):
        
        self.num_nodes = num_nodes
        self.samples_per_node = samples_per_node
        self.temporal_span_days = temporal_span_days
        self.noise_level = noise_level
        self.use_fl_metrics = use_fl_metrics
        
        np.random.seed(seed)
        random.seed(seed)
        
        # init nodes
        self.nodes = self._initialize_nodes()
        
        # global patterns
        self.global_patterns = self._initialize_simple_patterns()
        
        # cross-node stuff
        self.cross_node_patterns = self._initialize_cross_node_patterns()
        
        # pattern cursor
        self._pattern_cursor = 0
        
        # market stuff
        self._init_market_and_shocks()
    
    def _init_market_and_shocks(self):
        """Setup market factors"""
        n = self.num_nodes * 1200 * 2  # upper bound based on max samples
        t = np.linspace(0, 1, n)
        
        # market signal
        market = (
            0.5 * np.sin(2 * np.pi * t) +  # Annual cycle
            0.3 * np.sin(4 * np.pi * t)     # Semi-annual
        )
        self._market_index = (market - market.mean()) / (market.std() + 1e-8)
        
        # shock windows
        self._global_shock_spans = [
            (0.25, 0.30),  # Q1 end shock
            (0.70, 0.75),  # Q3 shock
        ]
        
    def _initialize_simple_patterns(self) -> Dict[str, np.ndarray]:
        """Setup global patterns"""
        num_total_samples = self.num_nodes * 1200 * 2  # Extra buffer
        
        # Create time index
        time_index = np.linspace(0, 1, num_total_samples)
        
        patterns = {
            # concept drift
            'concept_drift': 1.0 + 0.35 * time_index,
            
            # seasonal pattern
            'seasonal': (
                1.0 + 
                0.3 * np.sin(2 * np.pi * time_index) +
                0.15 * np.sin(4 * np.pi * time_index)
            ),
            
            # weekly pattern
            'weekly': 1.0 + 0.22 * np.sin(52 * 2 * np.pi * time_index),
        }
        
        return patterns
    
    def _initialize_cross_node_patterns(self) -> Dict[str, np.ndarray]:
        """Setup node interactions"""
        # correlation matrix
        node_interaction_matrix = np.array([
            [1.0, 0.6, 0.3, 0.3, 0.4, 0.4],
            [0.6, 1.0, 0.5, 0.3, 0.3, 0.3],
            [0.3, 0.5, 1.0, 0.6, 0.3, 0.4],
            [0.3, 0.3, 0.6, 1.0, 0.5, 0.4],
            [0.4, 0.3, 0.3, 0.5, 1.0, 0.6],
            [0.4, 0.3, 0.4, 0.4, 0.6, 1.0],
        ])
        
        return {
            'node_interactions': node_interaction_matrix,
            'network_effect_threshold': 3,
        }
        
    def _initialize_nodes(self) -> List[TransportNode]:
        """Setup nodes with data limits"""
        nodes = []
        
        sample_sizes = [500, 600, 450, 550, 650, 400]
        
        node_configs = [
            {
                'specialization': 'maritime',
                'base_location': 'Porto de Sines',
                'distribution': {'maritime': 0.5, 'rail': 0.25, 'road': 0.25},
                'temporal_coverage': 'morning',
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['port_strike'],
                'preferred_routes': [
                    ('Porto de Sines', 'Porto de Lisboa'),
                    ('Porto de Sines', 'Porto de Leixões'),
                    ('Porto de Sines', 'Porto de Setúbal'),
                ]
            },
            {
                'specialization': 'rail',
                'base_location': 'Lisboa',
                'distribution': {'maritime': 0.35, 'rail': 0.4, 'road': 0.25},
                'temporal_coverage': 'afternoon',  # 12pm-6pm
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['extreme_weather'],
                'preferred_routes': [
                    ('Lisboa', 'Porto'),
                    ('Lisboa', 'Coimbra'),
                    ('Lisboa', 'Évora'),
                ]
            },
            {
                'specialization': 'road',
                'base_location': 'Porto',
                'distribution': {'maritime': 0.35, 'rail': 0.25, 'road': 0.4},
                'temporal_coverage': 'evening',  # 6pm-12am
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['equipment_failure'],
                'preferred_routes': [
                    ('Porto', 'Lisboa'),
                    ('Porto', 'Braga'),
                    ('Porto', 'Viseu'),
                ]
            },
            {
                'specialization': 'intermodal',
                'base_location': 'Porto de Lisboa',
                'distribution': {'maritime': 0.4, 'rail': 0.3, 'road': 0.3},
                'temporal_coverage': 'night',  # 12am-6am
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['port_strike', 'extreme_weather'],
                'preferred_routes': [
                    ('Porto de Lisboa', 'Faro'),
                    ('Porto de Sines', 'Évora'),
                    ('Porto de Lisboa', 'Porto de Setúbal'),
                ]
            },
            {
                'specialization': 'road',
                'base_location': 'Coimbra',
                'distribution': {'maritime': 0.3, 'rail': 0.35, 'road': 0.35},
                'temporal_coverage': 'morning',  # 6am-12pm
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['equipment_failure'],
                'preferred_routes': [
                    ('Coimbra', 'Lisboa'),
                    ('Coimbra', 'Porto'),
                    ('Coimbra', 'Viseu'),
                ]
            },
            {
                'specialization': 'maritime',
                'base_location': 'Porto de Leixões',
                'distribution': {'maritime': 0.45, 'rail': 0.3, 'road': 0.25},
                'temporal_coverage': 'afternoon',  # 12pm-6pm
                'route_coverage_percent': 0.25,
                'sensor_quality_range': (0.65, 0.75),
                'rare_events': ['port_strike', 'extreme_weather'],
                'preferred_routes': [
                    ('Porto de Leixões', 'Porto de Lisboa'),
                    ('Porto de Leixões', 'Porto de Aveiro'),
                    ('Porto de Leixões', 'Porto de Sines'),
                ]
            }
        ]
        
        for i, config in enumerate(node_configs[:self.num_nodes]):
            # Build fleet
            fleet = {}
            fleet['maritime'] = random.sample(VEHICLE_CLASSES['maritime'], k=2)
            fleet['rail'] = random.sample(VEHICLE_CLASSES['rail'], k=2)
            fleet['road'] = random.sample(VEHICLE_CLASSES['road'], k=2)
            
            # sensor quality
            quality_range = config['sensor_quality_range']
            data_quality_sensors = {
                'gps': np.random.uniform(quality_range[0], quality_range[1]),
                'temperature': np.random.uniform(quality_range[0], quality_range[1]),
                'fuel': np.random.uniform(quality_range[0], quality_range[1]),
                'weight': np.random.uniform(quality_range[0], quality_range[1]),
                'timestamp': np.random.uniform(quality_range[0], quality_range[1]),
            }
            
            nodes.append(TransportNode(
                node_id=f"NODE_{i:03d}",
                location=config['base_location'],
                specialization=config['specialization'],
                fleet_composition=fleet,
                data_quality_sensors=data_quality_sensors,
                preferred_routes=config['preferred_routes'],
                distribution=config.get('distribution'),
                temporal_coverage=config.get('temporal_coverage', 'all'),
                route_coverage_percent=config.get('route_coverage_percent', 0.25),
                rare_event_visibility=config.get('rare_events', [])
            ))
        
        return nodes
    
    def _calculate_distance(self, origin: str, destination: str) -> float:
        """Get distance between locations"""
        loc1 = LOCATIONS[origin]
        loc2 = LOCATIONS[destination]
        
        # Haversine formula
        R = 6371  # Earth radius in km
        lat1, lon1 = np.radians(loc1.lat), np.radians(loc1.lon)
        lat2, lon2 = np.radians(loc2.lat), np.radians(loc2.lon)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        distance = R * c
        
        # Route adjustments
        if loc1.type == 'port' and loc2.type == 'port':
            distance *= 1.1
        elif 'inland' in loc1.type or 'inland' in loc2.type:
            distance *= 1.15
            
        return distance
    
    def _get_season(self, date: datetime) -> str:
        """Get season from date"""
        month = date.month
        if month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        elif month in [6, 7, 8]:
            return 'summer'
        else:
            return 'autumn'
    
    def _is_holiday(self, date: datetime) -> bool:
        """Check if holiday"""
        date_only = date.date()
        return any(holiday.date() == date_only for holiday in PORTUGUESE_HOLIDAYS)
    
    def _calculate_port_congestion(self, port: str, hour: int) -> float:
        """Get port congestion level"""
        if port not in PORT_CHARACTERISTICS:
            return 0.3
        
        char = PORT_CHARACTERISTICS[port]
        base = char['base_congestion']
        
        if hour in char['peak_hours']:
            base *= 1.3
        elif hour in [h-1 for h in char['peak_hours']] + [h+1 for h in char['peak_hours']]:
            base *= 1.15
        
        return min(1.0, base * np.random.uniform(0.95, 1.05))
    
    def _generate_rare_event(self, node: TransportNode, sample_idx: int) -> Dict[str, float]:
        """Generate rare events"""
        event_impacts = {'eta_multiplier': 1.0, 'cost_multiplier': 1.0}
        
        for event_name, event_config in RARE_EVENTS.items():
            if event_name not in node.rare_event_visibility:
                continue
            
            if random.random() < event_config['probability_per_node']:
                event_impacts['eta_multiplier'] *= event_config['impact']['eta_multiplier']
                event_impacts['cost_multiplier'] *= event_config['impact']['cost_multiplier']
        
        return event_impacts
    
    def _generate_realistic_features(self, node: TransportNode, num_samples: int, 
                                    global_pattern_offset: int) -> pd.DataFrame:
        """Generate feature data"""
        features = []
        start_date = datetime.now() - timedelta(days=self.temporal_span_days)
        
        sample_count = 0
        attempts = 0
        max_attempts = num_samples * 5
        
        while sample_count < num_samples and attempts < max_attempts:
            attempts += 1
            
            # Temporal features
            timestamp = start_date + timedelta(days=random.uniform(0, self.temporal_span_days))
            hour = timestamp.hour
            
            # 6-hour windows
            temporal_coverage = node.temporal_coverage
            skip_sample = False
            
            if temporal_coverage == 'morning' and not (6 <= hour < 12):
                skip_sample = random.random() > 0.15
            elif temporal_coverage == 'afternoon' and not (12 <= hour < 18):
                skip_sample = random.random() > 0.15
            elif temporal_coverage == 'evening' and not (18 <= hour < 24):
                skip_sample = random.random() > 0.15
            elif temporal_coverage == 'night' and not (0 <= hour < 6):
                skip_sample = random.random() > 0.15
                
            if skip_sample:
                continue
            
            day_of_week = timestamp.weekday()
            month = timestamp.month
            season = self._get_season(timestamp)
            is_weekend = day_of_week >= 5
            is_holiday = self._is_holiday(timestamp)
            
            # route coverage
            route_coverage = node.route_coverage_percent
            
            if random.random() < 0.7 and node.preferred_routes:
                origin, destination = random.choice(node.preferred_routes)
            else:
                # pick routes
                all_routes = list(LOCATIONS.keys())
                visible_routes = random.sample(all_routes, 
                                             max(5, int(len(all_routes) * route_coverage)))
                origin = random.choice(visible_routes)
                destination = random.choice([k for k in visible_routes if k != origin])
            
            # Transport mode selection
            distribution = node.distribution
            mode_choice = np.random.choice(
                ['maritime', 'rail', 'road'],
                p=[distribution['maritime'], distribution['rail'], distribution['road']]
            )
            
            # Determine route type
            if mode_choice == 'maritime' and LOCATIONS[origin].type == 'port':
                route_type = 'maritime'
                vehicle_class = random.choice(node.fleet_composition['maritime'])
            elif mode_choice == 'rail':
                route_type = 'rail'
                vehicle_class = random.choice(node.fleet_composition['rail'])
            else:
                route_type = 'road'
                vehicle_class = random.choice(node.fleet_composition['road'])
            
            # Calculate base features
            origin_loc = LOCATIONS[origin]
            dest_loc = LOCATIONS[destination]
            
            distance_km = self._calculate_distance(origin, destination)
            
            if random.random() < 0.15:
                # GPS error
                distance_km = distance_km * np.random.uniform(0.85, 1.15)
            
            transfer_time = 0
            
            # Weather (less extreme)
            base_temp = {'winter': 10, 'spring': 15, 'summer': 25, 'autumn': 18}[season]
            temperature = base_temp + np.random.normal(0, 3)
            is_raining = random.random() < {'winter': 0.3, 'spring': 0.25, 'summer': 0.1, 'autumn': 0.25}[season]
            wind_speed = np.random.gamma(2, 3)
            
            # Congestion
            congestion_origin = self._calculate_port_congestion(origin, hour) if origin_loc.type == 'port' else np.random.uniform(0.3, 0.5)
            congestion_dest = self._calculate_port_congestion(destination, hour) if dest_loc.type == 'port' else np.random.uniform(0.3, 0.5)
            
            if random.random() < 0.10:
                # bad congestion reading
                congestion_origin = min(1.0, congestion_origin * np.random.uniform(0.7, 1.5))
            
            # Vehicle and cargo
            vehicle_capacity = vehicle_class.capacity_teu if vehicle_class else 100
            container_teu = min(vehicle_capacity, max(1, np.random.gamma(3, 8)))
            payload_weight = container_teu * np.random.uniform(12000, 22000)
            container_utilization = container_teu / vehicle_capacity if vehicle_capacity > 0 else 0
            
            # Container type
            container_type = np.random.choice(
                ['standard', 'reefer', 'hazmat', 'oversized'],
                p=[0.75, 0.15, 0.07, 0.03]
            )
            
            # Cargo characteristics
            is_hazmat = container_type == 'hazmat'
            is_refrigerated = container_type == 'reefer'
            is_fragile = random.random() < 0.15
            priority_level = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.2, 0.4, 0.2, 0.1])
            
            # Driver regulations
            if route_type == 'road':
                driving_hours_today = np.random.uniform(2, 8)
                driving_hours_week = np.random.uniform(driving_hours_today, 45)
                needs_rest = driving_hours_today > 7.5 or driving_hours_week > 40
            else:
                driving_hours_today = 0
                driving_hours_week = 0
                needs_rest = False
            
            # Holiday impact
            holiday_impact = 1.3 if is_holiday else (1.15 if is_weekend else 1.0)
            
            # Generate rare events
            rare_events = self._generate_rare_event(node, sample_count)
            
            # Build feature dictionary
            feature_dict = {
                'timestamp': timestamp,
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month,
                'season': season,
                'is_weekend': is_weekend,
                'is_holiday': is_holiday,
                'origin': origin,
                'destination': destination,
                'origin_lat': origin_loc.lat,
                'origin_lon': origin_loc.lon,
                'dest_lat': dest_loc.lat,
                'dest_lon': dest_loc.lon,
                'origin_type': origin_loc.type,
                'dest_type': dest_loc.type,
                'origin_region': origin_loc.region,
                'dest_region': dest_loc.region,
                'distance_km': distance_km,
                'route_type': route_type,
                'transfer_time_hours': transfer_time,
                'vehicle_class': vehicle_class.subclass if vehicle_class else 'mixed',
                'vehicle_emission_class': vehicle_class.emission_class if vehicle_class else 'mixed',
                'vehicle_capacity_teu': vehicle_capacity,
                'container_type': container_type,
                'payload_weight_kg': payload_weight,
                'total_weight_kg': payload_weight + 2200 * container_teu,
                'container_teu': container_teu,
                'container_utilization': container_utilization,
                'temperature_celsius': temperature,
                'is_raining': is_raining,
                'wind_speed_kmh': wind_speed,
                'congestion_origin': congestion_origin,
                'congestion_destination': congestion_dest,
                'holiday_impact_factor': holiday_impact,
                'is_hazmat': is_hazmat,
                'is_refrigerated': is_refrigerated,
                'is_fragile': is_fragile,
                'priority_level': priority_level,
                'driving_hours_today': driving_hours_today,
                'driving_hours_week': driving_hours_week,
                'needs_rest_break': needs_rest,
                'node_id': node.node_id,
                'node_specialization': node.specialization,
                'num_legs': 1,
                # Store rare event multipliers
                'rare_event_eta_mult': rare_events['eta_multiplier'],
                'rare_event_cost_mult': rare_events['cost_multiplier'],
            }
            
            features.append(feature_dict)
            sample_count += 1
        
        return pd.DataFrame(features)
    
    def _calculate_realistic_targets(self, df: pd.DataFrame, node_idx: int, start_idx: int) -> pd.DataFrame:
        """Calculate target values"""
        
        pattern_len = len(df)
        s, e = start_idx, start_idx + pattern_len
        
        # wrap around if needed
        def _slice(arr):
            L = len(arr)
            if e <= L:
                return arr[s:e]
            return np.concatenate([arr[s % L:], arr[:e % L]])[:pattern_len]
        
        # get patterns
        drift = _slice(self.global_patterns['concept_drift'])
        seasonal = _slice(self.global_patterns['seasonal'])
        weekly = _slice(self.global_patterns['weekly'])
        market_raw = _slice(self._market_index)
        m_norm = (market_raw - np.mean(market_raw)) / (np.std(market_raw) + 1e-8)
        
        # node interactions
        node_interaction_strength = self.cross_node_patterns['node_interactions'][node_idx, :]
        
        # Calculate base ETA with clearer relationships
        eta_hours = []
        for idx, row in df.iterrows():
            # base calc
            if row['route_type'] == 'maritime':
                base_eta = row['distance_km'] / 35
            elif row['route_type'] == 'rail':
                base_eta = row['distance_km'] / 75
            else:  # road
                base_eta = row['distance_km'] / 65
            
            # congestion impact
            congestion_factor = 1 + 0.3 * (row['congestion_origin'] + row['congestion_destination']) / 2
            
            # weather
            weather_delay = 1.05 if row['is_raining'] else 1.0
            weather_delay *= 1 + 0.001 * row['wind_speed_kmh']
            
            # calc ETA
            eta = base_eta * congestion_factor * weather_delay
            eta += row['transfer_time_hours']
            
            if row['needs_rest_break']:
                eta += 0.5
            
            # Apply rare event multiplier
            eta *= row['rare_event_eta_mult']
            
            eta_hours.append(eta)
        
        df['eta_hours'] = eta_hours
        
        # node bias (averages out)
        node_biases = [0.10, -0.08, 0.09, -0.06, 0.08, -0.10]
        node_bias_factor = 1.0 + node_biases[node_idx]
        df['eta_hours'] = df['eta_hours'] * node_bias_factor
        
        # apply patterns
        # drift
        df['eta_hours'] = df['eta_hours'] * drift
        
        # seasonal
        df['eta_hours'] = df['eta_hours'] * seasonal
        
        # weekly
        df['eta_hours'] = df['eta_hours'] * weekly
        
        # cross-node effect
        network_effect = np.mean(node_interaction_strength) * 0.20
        df['eta_hours'] = df['eta_hours'] * (1.0 + network_effect)
        
        # market factor + shocks
        t0 = datetime.now() - timedelta(days=self.temporal_span_days)
        tpos = (df['timestamp'] - t0).dt.total_seconds() / (self.temporal_span_days * 24 * 3600)
        
        shock_mask = np.zeros(pattern_len, dtype=bool)
        for a, b in self._global_shock_spans:
            shock_mask |= (tpos >= a) & (tpos <= b)
        
        # market influence
        alpha_market_eta = 0.35
        eta_shock_mult = np.where(shock_mask, 1.5, 1.0)
        
        df['eta_hours'] *= (1.0 + alpha_market_eta * m_norm) * eta_shock_mult
        
        # fuel consumption
        fuel_consumption = []
        for _, row in df.iterrows():
            if 'maritime' in row['route_type']:
                base_fuel = 2200 * (row['distance_km'] / 100)
                weather_factor = 1 + 0.05 * row['wind_speed_kmh'] / 50
            elif 'rail' in row['route_type']:
                base_fuel = 40 * (row['distance_km'] / 100)
                weather_factor = 1.0
            else:
                base_fuel = 30 * (row['distance_km'] / 100)
                weather_factor = 1.02 if row['is_raining'] else 1.0
            
            fuel = base_fuel * weather_factor * (1 + 0.2 * row['congestion_origin'])
            fuel *= row['rare_event_cost_mult']
            fuel_consumption.append(fuel)
        
        df['fuel_consumption_liters'] = fuel_consumption
        df['fuel_consumption_liters'] = df['fuel_consumption_liters'] * drift
        
        # Calculate handling time
        handling_time = []
        for _, row in df.iterrows():
            if row['origin_type'] == 'port':
                base_time = 2.0 + 0.3 * row['container_teu']
                congestion_impact = 1 + 0.3 * row['congestion_origin']
            else:
                base_time = 0.5 + 0.1 * row['container_teu']
                congestion_impact = 1.1
            
            if row['is_hazmat']:
                base_time *= 1.3
            if row['is_refrigerated']:
                base_time *= 1.15
            
            handling = base_time * congestion_impact
            handling_time.append(handling)
        
        df['handling_time_hours'] = handling_time
        
        # Calculate FL metrics if needed
        if self.use_fl_metrics:
            # cost calc
            df['fuel_cost'] = df['fuel_consumption_liters'] * 1.2
            df['labor_cost'] = df['distance_km'] * 0.12
            df['maintenance_cost'] = df['distance_km'] * 0.06
            df['port_fees'] = df.apply(lambda r: 40 * r['container_teu'] if 'port' in r['origin_type'] else 0, axis=1)
            df['total_cost'] = df['fuel_cost'] + df['labor_cost'] + df['maintenance_cost'] + df['port_fees']
            
            # Moderate market effect
            beta_market_cost = 0.25
            cost_shock_mult = np.where(shock_mask, 1.35, 1.0)
            df['total_cost'] *= (1.0 + beta_market_cost * m_norm) * cost_shock_mult
            
            df['cost_per_teu_km'] = df.apply(
                lambda r: r['total_cost'] / (r['container_teu'] * r['distance_km']) 
                if r['container_teu'] > 0 and r['distance_km'] > 0 else 1.0,
                axis=1
            )
            
            df['cost_per_teu_km'] = df['cost_per_teu_km'] * drift
            df['cost_per_teu_km'] = df['cost_per_teu_km'].clip(0.2, 5.0)
            
            # asset utilization
            utilization_scores = []
            for _, row in df.iterrows():
                container_util = row['container_utilization'] * 100
                hour = row['hour']
                
                # time-based util
                if 8 <= hour <= 17:
                    time_util = 1.0
                elif 6 <= hour < 8 or 17 < hour <= 20:
                    time_util = 0.85
                else:
                    time_util = 0.7
                
                route_efficiency = min(1.0, row['distance_km'] / 400)
                priority_bonus = 1.0 + 0.03 * row['priority_level']
                
                utilization = (
                    container_util * 0.5 +
                    time_util * 100 * 0.25 +
                    route_efficiency * 100 * 0.15 +
                    min(100, priority_bonus * 80) * 0.1
                )
                
                utilization_scores.append(utilization)
            
            df['asset_utilization_score'] = utilization_scores
            gamma_market_util = 0.15
            df['asset_utilization_score'] *= (1.0 + gamma_market_util * m_norm)
            df['asset_utilization_score'] = df['asset_utilization_score'].clip(20, 90)
        
        # add noise
        noise_cols = ['eta_hours', 'fuel_consumption_liters', 'handling_time_hours']
        if self.use_fl_metrics:
            noise_cols.extend(['cost_per_teu_km', 'asset_utilization_score'])
        
        for col in noise_cols:
            if col in df.columns:
                # noise from sensor quality
                avg_quality = np.mean(list(self.nodes[node_idx].data_quality_sensors.values()))
                noise_factor = (1 - avg_quality) * 1.0
                
                # add noise
                random_noise = np.random.normal(0, noise_factor * df[col].std(), len(df))
                systematic_bias = (1 - avg_quality) * df[col].mean() * 0.10
                
                df[col] = df[col] + random_noise + systematic_bias
        
        # cleanup temp cols
        df = df.drop(columns=['rare_event_eta_mult', 'rare_event_cost_mult'], errors='ignore')
        
        return df
    
    def generate_federated_datasets(self) -> Dict[str, pd.DataFrame]:
        """Generate datasets for nodes"""
        federated_data = {}
        
        for node_idx, node in enumerate(self.nodes):
            print(f"Generating data for {node.node_id}...")
            
            sample_sizes = [1000, 1200, 900, 1100, 1300, 800]
            target_samples = sample_sizes[node_idx] if node_idx < len(sample_sizes) else self.samples_per_node
            
            # Generate features
            features_df = self._generate_realistic_features(node, target_samples, self._pattern_cursor)
            
            # Calculate targets
            data_df = self._calculate_realistic_targets(features_df, node_idx, start_idx=self._pattern_cursor)
            
            # Update cursor
            self._pattern_cursor += len(features_df)
            
            federated_data[node.node_id] = data_df
            
            print(f"  Generated {len(data_df)} samples")
            print(f"  Temporal coverage: {node.temporal_coverage}")
            print(f"  Route coverage: {node.route_coverage_percent:.1%}")
            print(f"  Avg sensor quality: {np.mean(list(node.data_quality_sensors.values())):.2f}")
        
        return federated_data
    
    def save_datasets(self, federated_data: Dict[str, pd.DataFrame], output_dir: str = '/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_3/data/data_generation/datasets'):
        """Save datasets"""
        os.makedirs(output_dir, exist_ok=True)
        
        metadata = {
            'generator': 'PredictableFederatedDataGenerator',
            'version': '1.0.0',
            'generated_at': datetime.now().isoformat(),
            'num_nodes': self.num_nodes,
            'samples_per_node': 'variable',
            'features': self.get_feature_groups(),
            'targets': self.get_target_columns(),
            'use_fl_metrics': self.use_fl_metrics,
            'modifications': {
                'improved_predictability': True,
                'moderate_data_scarcity': True,
                'reduced_noise': True,
                'simplified_patterns': True,
                'better_sensor_quality': True,
                'clearer_relationships': True,
                'latent_global_factor': True,
                'mild_shocks': True
            },
            'nodes': {}
        }
        
        for node_id, data in federated_data.items():
            # Save CSV
            file_path = os.path.join(output_dir, f'{node_id}_data.csv')
            data.to_csv(file_path, index=False)
            
            # Add to metadata
            node = next(n for n in self.nodes if n.node_id == node_id)
            metadata['nodes'][node_id] = {
                'samples': len(data),
                'file': f'{node_id}_data.csv',
                'specialization': node.specialization,
                'location': node.location,
                'temporal_coverage': node.temporal_coverage,
                'route_coverage_percent': node.route_coverage_percent,
                'avg_sensor_quality': float(np.mean(list(node.data_quality_sensors.values()))),
                'rare_events_visible': node.rare_event_visibility,
            }
        
        # Save metadata
        metadata_path = os.path.join(output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nDatasets saved to {output_dir}/")
        print(f"Metadata saved to {metadata_path}")
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get feature groups"""
        return {
            'temporal': ['hour', 'day_of_week', 'month', 'season', 'is_weekend', 'is_holiday'],
            'geographic': ['origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 
                          'origin_type', 'dest_type', 'origin_region', 'dest_region'],
            'route': ['distance_km', 'route_type', 'transfer_time_hours', 'num_legs'],
            'vehicle': ['vehicle_class', 'vehicle_emission_class', 'vehicle_capacity_teu'],
            'container': ['container_type', 'payload_weight_kg', 'total_weight_kg', 
                         'container_teu', 'container_utilization'],
            'weather': ['temperature_celsius', 'is_raining', 'wind_speed_kmh'],
            'congestion': ['congestion_origin', 'congestion_destination', 'holiday_impact_factor'],
            'cargo': ['is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level'],
            'regulations': ['driving_hours_today', 'driving_hours_week', 'needs_rest_break'],
            'categorical': ['origin', 'destination', 'season', 'node_specialization']
        }
    
    def get_target_columns(self) -> List[str]:
        """Get target columns"""
        if self.use_fl_metrics:
            return ['eta_hours', 'cost_per_teu_km', 'asset_utilization_score']
        else:
            return ['eta_hours', 'fuel_consumption_liters', 'handling_time_hours']
    
    def get_statistics(self, federated_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Get node statistics"""
        stats = []
        
        for node_id, data in federated_data.items():
            node = next(n for n in self.nodes if n.node_id == node_id)
            
            target_cols = self.get_target_columns()
            
            stat_dict = {
                'node_id': node_id,
                'samples': len(data),
                'specialization': node.specialization,
                'location': node.location,
                'temporal_coverage': node.temporal_coverage,
                'route_coverage': f"{node.route_coverage_percent:.1%}",
            }
            
            for col in target_cols:
                if col in data.columns:
                    stat_dict[f'{col}_mean'] = data[col].mean()
                    stat_dict[f'{col}_std'] = data[col].std()
            
            stat_dict['avg_sensor_quality'] = np.mean(list(node.data_quality_sensors.values()))
            
            stats.append(stat_dict)
        
        return pd.DataFrame(stats)


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    print("="*70)
    print("FEDERATED DATA GENERATOR")
    print("="*70)
    
    # Configuration for better predictability
    config = {
        'num_nodes': 6,
        'samples_per_node': 1050,
        'temporal_span_days': 1095,
        'noise_level': 0.08,
        'seed': 42,
        'use_fl_metrics': True
    }
    
    print("\nGenerating federated datasets...")
    
    # Generate data
    generator = PredictableFederatedDataGenerator(**config)
    federated_datasets = generator.generate_federated_datasets()
    
    # Save datasets
    generator.save_datasets(federated_datasets)
    
    # Display statistics
    stats_df = generator.get_statistics(federated_datasets)
    
    print("\n" + "-"*70)
    print("DATASET STATISTICS:")
    print("-"*70)
    print("\nNode Statistics:")
    print(stats_df.to_string(index=False))
    
    if generator.use_fl_metrics:
        print("\n" + "-"*70)
        print("BUSINESS METRICS BY NODE:")
        print("-"*70)
        
        for node_id, data in federated_datasets.items():
            node = next(n for n in generator.nodes if n.node_id == node_id)
            print(f"\n{node_id} ({node.specialization}):")
            print(f"  Samples: {len(data)}")
            print(f"  Sensor quality: {np.mean(list(node.data_quality_sensors.values())):.2f}")
            print(f"  ETA: {data['eta_hours'].mean():.1f} ± {data['eta_hours'].std():.1f} hours")
            print(f"  Cost per TEU-km: €{data['cost_per_teu_km'].mean():.2f} ± €{data['cost_per_teu_km'].std():.2f}")
            print(f"  Asset Utilization: {data['asset_utilization_score'].mean():.1f}% ± {data['asset_utilization_score'].std():.1f}%")
    
    print("\n" + "="*70)
    print("DATA GENERATION COMPLETE")
    print("="*70)