"""D1 real-hand live recording, using the archived experiment's LinearFit7 models.
Shares camera UI and recording implementation with the maintained Ferina entry.
"""
import Realtime_Ferina_Three_Models_LinearFit5 as core
from Realtime_Ferina_Three_Models_LinearFit5 import np,torch,deque,BSpline,time,JointMLP,JointLSTM,KEYS,json,Path

class ComparisonEngine:
    gap = .10

    def __init__(self, args):
        self.size = args.size_cm
        self.mlp_samples = args.mlp_samples
        self.lstm_samples = args.lstm_samples
        fn = json.loads((args.models/'function.json').read_text(encoding='utf-8-sig'))
        self.function_spec = fn
        if fn['velocity_method'] != 'LinearFit7':
            raise ValueError('Expected the LinearFit7 model bundle.')
        self.velocity_scaling = fn['velocity_scaling']
        self.set_size(args.size_cm)
        self.low, self.span = fn['train_x_min'], fn['train_x_range']
        self.mlp, self.lstm = JointMLP(), JointLSTM()
        self.scales = []
        for model, name in [(self.mlp,'mlp5.pth'),(self.lstm,'lstm_full.pth')]:
            path = args.lstm_checkpoint if model is self.lstm and args.lstm_checkpoint else args.models/name
            ck = torch.load(path,map_location='cpu',weights_only=True)
            if (ck['velocity_method'] != fn['velocity_method']
                    or (path == args.models/name and ck['velocity_scaling'] != self.velocity_scaling)):
                raise ValueError(f'Velocity settings differ in {name}')
            if model is self.lstm:
                self.lstm_velocity_scaling = ck['velocity_scaling']
            model.load_state_dict(ck['state_dict'])
            model.eval()
            self.scales.append((float(ck['mean_mm']),float(ck['std_mm'])))
        if self.mlp_samples > 1:
            self.mlp.net[2].train()
        if self.lstm_samples > 1:
            self.lstm.head[0].train()
        self.reset()

    def set_size(self, size):
        if size not in (2, 3, 4):
            raise ValueError('Expected cube size 2, 3 or 4 cm')
        self.size = size
        spec = self.function_spec
        base, slope, velocity = np.asarray(spec['coefficients']).reshape(3, -1)
        self.function = BSpline(spec['knots'], base + (size - 3) * slope, spec['degree'])
        self.velocity_function = BSpline(spec['knots'], velocity, spec['degree'])
        self.reset()

    def reset(self,clear_initial=True):
        self.history = deque(maxlen=7)
        self.velocity_mm_s = np.nan
        self.state = self.previous = None
        if clear_initial:
            self.initial_distance = None
        self.normalized_distance = np.nan
        self.last_timing = dict.fromkeys(('function_ms','mlp_5f_ms','lstm_full_ms'), np.nan)

    @torch.inference_mode()
    def step(self,distance,timestamp,frame):
        if distance is None or not np.isfinite(distance) or distance <= 0 or not np.isfinite(timestamp):
            self.reset(False)
            return dict.fromkeys(KEYS,np.nan),False,True
        gap = self.previous is not None and (frame-self.previous[1]!=1 or
                                             not 0 < timestamp-self.previous[0] <= self.gap)
        if gap:
            self.reset(False)
        if self.initial_distance is None:
            self.initial_distance = distance
        self.previous = timestamp,frame
        self.history.append((distance,timestamp))
        self.velocity_mm_s = np.nan
        if len(self.history) < 7:
            return dict.fromkeys(KEYS, np.nan), False, gap

        distances, times = np.asarray(self.history).T
        self.velocity_mm_s = float(np.polyfit(times - times[-1], distances - distances[-1], 1)[0])
        scale = self.velocity_scaling
        velocity = (self.velocity_mm_s-scale['mean_mm_s'])/scale['std_mm_s']
        history = distances[-5:]/self.initial_distance
        x = self.normalized_distance = history[-1]

        start = time.perf_counter()
        spline_x = (x-self.low)/self.span
        function = float(self.function(spline_x) + velocity*self.velocity_function(spline_x))
        self.last_timing['function_ms'] = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        features = torch.tensor([*history,self.size,velocity],dtype=torch.float32)
        result = self.mlp(features.expand(self.mlp_samples,-1))
        mean,std = self.scales[0]
        mlp = torch.quantile(result,.5).item()*std+mean
        self.last_timing['mlp_5f_ms'] = (time.perf_counter()-start)*1000

        start = time.perf_counter()
        scale = self.lstm_velocity_scaling
        lstm_velocity = (self.velocity_mm_s-scale['mean_mm_s'])/scale['std_mm_s']
        features = torch.tensor([[[x,self.size,lstm_velocity]]],dtype=torch.float32)
        hidden,self.state = self.lstm.lstm(features,self.state)
        result = self.lstm.head(hidden[0].expand(self.lstm_samples,-1)).flatten()
        mean,std = self.scales[1]
        lstm = torch.quantile(result,.5).item()*std+mean
        self.last_timing['lstm_full_ms'] = (time.perf_counter()-start)*1000
        return dict(zip(KEYS,(function,mlp,lstm))),True,gap

def check_models(engine):
    distances = np.linspace(325, 42, 40) + np.sin(np.arange(40)/2)
    stamps = 100 + np.cumsum(.032 + .002*np.cos(np.arange(40)))
    for size in (2, 3, 4):
        engine.set_size(size)
        expected_features = []
        observed_lstm = []
        for i, (distance, stamp) in enumerate(zip(distances, stamps)):
            values, common, _ = engine.step(distance, stamp, i)
            assert common == (i >= 6)
            if not common:
                continue
            k = i
            velocity = np.polyfit(stamps[k-6:k+1] - stamps[k], distances[k-6:k+1], 1)[0]
            np.testing.assert_allclose(engine.velocity_mm_s, velocity)
            assert all(np.isfinite(list(values.values())))
            scale = engine.lstm_velocity_scaling
            expected_features.append([distances[k]/distances[0], size,
                                      (velocity-scale['mean_mm_s'])/scale['std_mm_s']])
            observed_lstm.append(values[KEYS[2]])
        if engine.lstm_samples == 1:
            with torch.inference_mode():
                prediction = engine.lstm(torch.tensor([expected_features], dtype=torch.float32))
            mean, std = engine.scales[1]
            np.testing.assert_allclose(observed_lstm, prediction.numpy().ravel()*std+mean, atol=1e-4)
        _, common, gap = engine.step(42, 103, 40)
        assert gap and not common and engine.state is None
    print('PASS: three sizes, causal velocity parity, LSTM state parity, and gap reset.')

def d1_settings(size):
    folder=core.ROOT/'Data'/'1101_D'/f'{size*10}mm'
    for path in sorted(folder.glob('2026*/settings.json')):
        settings=json.loads(path.read_text(encoding='utf-8-sig'))
        if all(k in settings for k in ('width','height','object_color')):
            return path,settings
    raise ValueError(f'No D1 detection settings for {size*10} mm')

if __name__=='__main__':
    core.DEFAULT_MODELS=core.ROOT/'Data/1101_D/Realtime_Models'
    core.OUTPUT=core.ROOT/'Data/1101_D/Realtime_New'
    core.ComparisonEngine=ComparisonEngine
    core.check_models=check_models
    core.size_settings=d1_settings
    core.main()
