"""Continuous-contact flight step for the open wind tunnel."""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


class ContactFlight:
    def __init__(self, config, bed):
        source = Path(__file__).with_suffix('.cpp')
        cache = source.parent / '__pycache__'
        cache.mkdir(exist_ok=True)
        library = cache / ('wind-contact-' + hashlib.sha256(source.read_bytes()+source.with_name('wind_splash.inc').read_bytes()).hexdigest()[:16] + '.so')
        if not library.exists():
            with TemporaryDirectory(dir=cache) as tmp:
                target = Path(tmp) / library.name
                subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(target)], check=True)
                os.replace(target, library)
        self.library = ctypes.CDLL(str(library))
        self.step = self.library.wind_contacts
        integer = ctypes.c_int
        double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        id_array = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        int_array = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        self.step.argtypes = [integer, double_array, id_array, int_array, double_array, double_array,
                              double_array, integer, integer, double_array, integer, integer,
                              ctypes.c_longlong, int_array, double_array, double_array, double_array,
                              ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.step.restype = integer
        self.splash = None
        self.track_inlet = config.get('boundary', {}).get('feed_g_m_s', 0.) > 0.
        self.splash_stats = np.zeros((5,5,12))
        if 'splash' in config:
            from snow_splash import make_table
            options = config['splash']
            scale = options.get('ejection_scale_m_s', 8.8)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Ejection energy scale must be positive')
            if config['contacts']['mode'] != 'midpoint' or not 0 < options['secondary_energy_fraction'] <= 1 or not 0 < options['secondary_angle_deg'] < 90:
                raise ValueError('Splash requires resolved contacts and physical launch parameters')
            self.lookup = make_table()
            create = self.library.snow_splash_create
            create.argtypes = [double_array,double_array,integer,ctypes.c_double,ctypes.c_double,ctypes.c_double]
            create.restype = ctypes.c_void_p
            self.splash = create(self.lookup, self.splash_stats, int(options['secondary']),
                                 options['secondary_energy_fraction'], options['secondary_angle_deg'], scale)
            self.library.snow_splash_destroy.argtypes = [ctypes.c_void_p]
            self.library.snow_splash_count.argtypes = [ctypes.c_void_p]
            self.library.snow_splash_count.restype = ctypes.c_size_t
            self.library.snow_splash_copy.argtypes = [ctypes.c_void_p,double_array]
            self.withdraw = self.library.snow_splash_withdraw
            self.withdraw.argtypes = [integer,double_array,integer,integer,integer]+[double_array]*10+[id_array,ctypes.c_void_p]
            self.withdraw.restype = integer
        self.mode = ['grid_end', 'event', 'midpoint', 'midpoint_end'].index(config['contacts']['mode'])
        self.mirror = 'flat_benchmark' in config
        self.seed = config['time']['seed'] + 58921
        self.shape = bed.shape
        impact = config.get('impact_return', dict(return_probability=0., capture_speed_m_s=.5,
                                                 speed_retention=1., exit_angle_deg=(20., 36.)))
        par = config['bed']
        plane=config.get('flat_benchmark',{}).get('sensor_x_m')
        if plane is not None and not par['x_limits_m'][0]<plane<=par['x_limits_m'][1]:
            raise ValueError('Optical plane must be inside the tunnel')
        self.sensor_mass_y = None if plane is None else np.zeros(bed.shape[1])
        self.settings = np.array([bed.dx, par['x_limits_m'][0], par['y_limits_m'][0], par['roof_m'],
                                  config['wind']['roughness_m'], 0., 0., impact['return_probability'],
                                  config['time']['step_s'], impact['capture_speed_m_s'], impact['speed_retention'],
                                  *impact['exit_angle_deg'], 0.,config.get('boundary',{}).get('circulation_ratio',0.),
                                  config.get('boundary',{}).get('wall_scale_m',.001),
                                  config.get('boundary',{}).get('duct_height_m',1.),plane or 0.], dtype=np.float64)

    def advance(self, grains, ids, contacts, draws, height, fields, speed, shear, returned_x, stats, partial_dt=None):
        self.settings[5:7] = speed, shear
        self.settings[13] = fields.shape[0] == 5
        outcomes = np.zeros(len(grains), dtype=np.int32)
        outlet_height = np.zeros(len(grains))
        err = self.step(len(grains), grains, ids, contacts, draws, height, fields, *self.shape,
                        self.settings, self.mode, self.mirror, self.seed, outcomes, outlet_height, returned_x, stats, self.splash,
                        None if partial_dt is None else partial_dt.ctypes.data,
                        None if self.sensor_mass_y is None else self.sensor_mass_y.ctypes.data)
        if err:
            raise ArithmeticError('Repeated encounters at the same bed contact')
        return outcomes, outlet_height

    def __del__(self):
        if getattr(self, 'splash', None):
            self.library.snow_splash_destroy(self.splash)

    def eject(self, bed, height, time, gross, picked, *, include_inlet=False):
        count = self.library.snow_splash_count(self.splash)
        if not count:
            return None
        requests = np.empty((count,13))
        self.library.snow_splash_copy(self.splash,requests)
        capacity = count*len(bed.original)
        children = np.empty((capacity,13))
        duration = np.empty(capacity)
        parent = np.empty(capacity, dtype=np.int64)
        geom = np.array([*self.settings[1:3],bed.dx,bed.rho*bed.area,time])
        inlet_share = np.empty(capacity) if self.track_inlet else None
        used = self.withdraw(count,requests,*bed.shape,len(bed.original),geom,bed.original,bed.cover,
                             bed.first,height,self.splash_stats,gross,picked,children,duration,parent,
                             None if inlet_share is None else inlet_share.ctypes.data)
        if used:
            batch = children[:used],duration[:used],parent[:used]
            if include_inlet:
                return (*batch,None if inlet_share is None else inlet_share[:used])
            return batch
