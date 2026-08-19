import numpy as np
import h5py as h5
from sklearn.utils import shuffle
import sys
import os
import tensorflow as tf
import gc
import random
import itertools
import pickle, copy
from scipy.stats import norm
from hvd_compat import hvd


def setup_gpus():
    hvd.init()
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        tf.config.experimental.set_visible_devices(gpus[hvd.local_rank()], 'GPU')


def get_model_name(flags, fine_tune=False, add_string=""):
    model_name = 'PET_{}_{}_{}_{}_{}_{}_{}{}.weights.h5'.format(
        flags.dataset,
        flags.num_layers,
        'local' if flags.local else 'nolocal',
        'layer_scale' if flags.layer_scale else 'nolayer_scale',
        'simple' if flags.simple else 'token',
        'fine_tune' if fine_tune else 'baseline',
        flags.mode,
        add_string,
    )
    return model_name


def load_pickle(folder, f):
    file_name = os.path.join(folder, 'histories', f.replace(".weights.h5", ".pkl"))
    with open(file_name, 'rb') as file_pi:
        history_dict = pickle.load(file_pi)
    return history_dict


def revert_npart(npart, name='30'):
    # Reverse the preprocessing to recover the particle multiplicity
    stats = {'30': (29.03636, 2.7629626),
             '49': (21.66242333, 8.86935969),
             '150': (49.398304, 20.772636),
             '279': (57.28675, 29.41252836)}
    mean, std = stats[name]
    return np.round(npart * std + mean).astype(np.int32)


class DataLoader:
    """Base class for all data loaders with common preprocessing methods."""

    def __init__(self, path, batch_size=512, rank=0, size=1, **kwargs):
        self.path = path
        self.batch_size = batch_size
        self.rank = rank
        self.size = size

        self.mean_part = [0.0, 0.0, -0.0278,
                          1.8999407, -0.027, 2.244736, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.std_part = [0.215, 0.215, 0.070,
                         1.2212526, 0.069, 1.2334691, 1.0,
                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        self.mean_jet = [6.18224920e+02, 0.0, 1.2064709e+02, 3.94133173e+01]
        self.std_jet = [106.71761, 0.88998157, 40.196922, 15.096386]

        self.part_names = ['$\eta_{rel}$', '$\phi_{rel}$', 'log($1 - p_{Trel}$)', 'log($p_{T}$)', 'log($1 - E_{rel}$)',
                           'log($E$)', '$\Delta$R']
        self.jet_names = ['Jet p$_{T}$ [GeV]', 'Jet $\eta$', 'Jet Mass [GeV]', 'Multiplicity']

    def pad(self, x, num_pad):
        return np.pad(x, pad_width=((0, 0), (0, 0), (0, num_pad)),
                      mode='constant', constant_values=0)

    def data_from_file(self, file_path, preprocess=False):
        with h5.File(file_path, 'r') as file:
            data_chunk = file['data'][:]
            mask_chunk = data_chunk[:, :, 2] != 0

            jet_chunk = file['jet'][:]
            label_chunk = file['pid'][:]

            if preprocess:
                data_chunk = self.preprocess(data_chunk, mask_chunk)
                data_chunk = self.pad(data_chunk, num_pad=self.num_pad)
                jet_chunk = self.preprocess_jet(jet_chunk)

            points_chunk = data_chunk[:, :, :2]

        return [data_chunk, points_chunk, mask_chunk, jet_chunk], label_chunk

    def make_eval_data(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)

        tf_zip = tf.data.Dataset.from_tensor_slices(
            {'input_features': X,
             'input_points': X[:, :, :2],
             'input_mask': self.mask.astype(np.float32),
             'input_jet': jet,
             'input_time': np.zeros((self.jet.shape[0], 1)), })

        return tf_zip.cache().batch(self.batch_size).prefetch(tf.data.AUTOTUNE), self.y

    def make_tfdata(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)
        tf_zip = tf.data.Dataset.from_tensor_slices(
            {'input_features': X,
             'input_points': X[:, :, :2],
             'input_mask': self.mask.astype(np.float32),
             'input_jet': jet})

        tf_y = tf.data.Dataset.from_tensor_slices(self.y)
        del self.X, self.y, self.mask
        gc.collect()

        return tf.data.Dataset.zip((tf_zip, tf_y)).cache().shuffle(self.batch_size * 100).batch(
            self.batch_size).prefetch(tf.data.AUTOTUNE)

    def load_data(self, path, batch_size=512, rank=0, size=1, nevts=None):
        # self.path = path

        self.X = h5.File(self.path, 'r')['data'][rank:nevts:size]
        self.y = h5.File(self.path, 'r')['pid'][rank:nevts:size]
        self.jet = h5.File(self.path, 'r')['jet'][rank:nevts:size]
        self.mask = self.X[:, :, 2] != 0

        # self.batch_size = batch_size
        self.nevts = h5.File(self.path, 'r')['data'].shape[0] if nevts is None else nevts
        self.num_part = self.X.shape[1]
        self.num_jet = self.jet.shape[1]

    def preprocess(self, x, mask):
        num_feat = x.shape[-1]
        return mask[:, :, None] * (x[:, :, :num_feat] - self.mean_part[:num_feat]) / self.std_part[:num_feat]

    def preprocess_jet(self, x):
        return (x - self.mean_jet) / self.std_jet

    def revert_preprocess(self, x, mask):
        num_feat = x.shape[-1]
        new_part = mask[:, :, None] * (x[:, :, :num_feat] * self.std_part[:num_feat] + self.mean_part[:num_feat])
        # log pt rel and log e rel  should always be negative or 0
        new_part[:, :, 2] = np.minimum(new_part[:, :, 2], 0.0)
        return new_part

    def revert_preprocess_jet(self, x):
        new_x = self.std_jet * x + self.mean_jet
        # Convert multiplicity back into integers
        new_x[:, -1] = np.round(new_x[:, -1])
        new_x[:, -1] = np.clip(new_x[:, -1], 1, self.num_part)
        return new_x


class EicPythiaDataLoader(DataLoader):
    '''based off jetnet. No jets, just events and particles'''

    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.mean_part = [-6.57722423e-01, -1.32635604e-04, -1.35429178,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.std_part = [1.43289689, 0.95137615, 1.49257704,
                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.mean_jet = [6.48229788, -2.52708796, 21.66242333]
        self.std_jet = [2.82288916, 0.4437837, 8.86935969]

        self.part_names = ['$\eta_{rel}$', '$\phi_{rel}$', 'log($p_{Trel}$)',
                           'charge', 'is proton', 'is neutron', 'is kaon',
                           'is pion', 'is neutrino',
                           'is muon', 'is electron',
                           'is photon', 'is pi0']
        self.jet_names = ['electron $p_T$ [GeV]', 'electron $\eta$', 'Multiplicity']

        def add_noise(self, x, shape=None):
            # Add noise to the event multiplicity
            if shape is None:
                noise = np.random.uniform(-0.3, 0.3, x.shape[0])
                x[:, -1] += noise[:, None]
            else:
                noise = np.random.uniform(-0.3, 0.3, shape)
                x[:, :, 4:] += noise[:, None]
            return x

        def preprocess_jet(self, x):
            # new_x = self.add_noise(copy.deepcopy(x))
            return (new_x - self.mean_jet) / self.std_jet

        def preprocess(self, x, mask):
            num_feat = x.shape[-1]
            # new_x = self.add_noise(copy.deepcopy(x),x[:,:,4:].shape)
            return mask[:, :, None] * (new_x[:, :, :num_feat] - self.mean_part[:num_feat]) / self.std_part[:num_feat]

        self.load_data(path, batch_size, rank, size)
        # the model is not conditioned
        self.y = np.zeros((self.X.shape[0], 1))
        if rank == 0:
            print(f"Loaded dataset with {self.num_part} particles")
        self.num_feat = self.X.shape[2]
        self.num_classes = self.y.shape[1]
        self.num_pad = 0
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]

    def revert_preprocess(self, x, mask):
        num_feat = x.shape[-1]
        new_part = mask[:, :, None] * (x[:, :, :num_feat] * self.std_part[:num_feat] + self.mean_part[:num_feat])
        # one hot encode the pids again
        max_indices = np.argmax(new_part[:, :, 4:], axis=-1)
        pids = np.zeros_like(new_part[:, :, 4:])
        pids[np.arange(new_part.shape[0])[:, None], np.arange(new_part.shape[1]), max_indices] = 1
        new_part[:, :, 4:] = pids

        return new_part


class JetNetDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1, big=False):
        super().__init__(path, batch_size, rank, size)
        if big:
            self.mean_part = [0.0, 0.0, -0.0217,
                              1.895, -0.022, 2.13, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.std_part = [0.115, 0.115, -0.054,
                             1.549, 0.054, 1.57, 1.0,
                             1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

            self.mean_jet = [1.0458962e+03, 3.6804923e-03, 9.4020386e+01, 4.9398304e+01]
            self.std_jet = [123.23525, 0.7678173, 43.103817, 20.772703]
        else:
            self.mean_part = [0.0, 0.0, -0.035,
                              2.791, -0.035, 3.03, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.std_part = [0.09, 0.09, 0.067,
                             1.241, 0.067, 1.26, 1.0,
                             1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

            self.mean_jet = [1.0458962e+03, 3.6804923e-03, 9.4020386e+01, 2.9036360e+01]
            self.std_jet = [123.23525, 0.7678173, 43.103817, 2.76302]

        def add_noise(self, x):
            # Add noise to the jet multiplicity
            noise = np.random.uniform(-0.5, 0.5, x.shape[0])
            x[:, -1] += noise[:, None]
            return x

        def preprocess_jet(self, x):
            new_x = self.add_noise(copy.deepcopy(x))
            return (new_x - self.mean_jet) / self.std_jet

        self.load_data(path, batch_size, rank, size)
        self.big = big
        self.num_pad = 6
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class LHCODataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1,
                 mjjmin=2300,
                 mjjmax=5000, nevts=-1):
        super().__init__(path, batch_size, rank, size)

        self.mean_part = [0.0, 0.0, -0.019,
                          1.83, -0.019, 2.068, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.std_part = [0.26, 0.26, 0.066,
                         1.452, 0.064, 1.46, 1.0,
                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        self.mean_jet = [1.28724651e+03, -4.81260266e-05, 0.0, 2.05052711e+02, 5.72253125e+01]
        self.std_jet = [244.15460668, 0.74111563, 1.0, 151.10313677, 29.44343823]

        self.path = path
        if nevts < 0:
            self.nevts = h5.File(self.path, 'r')['jet'].shape[0]
        else:
            self.nevts = nevts
        self.size = size

        self.jet = h5.File(self.path, 'r')['jet'][rank:int(self.nevts):size]
        self.X = h5.File(self.path, 'r')['data'][rank:int(self.nevts):size]
        # Min pT cut
        self.X = self.X * (self.X[:, :, :, 3:4] > -0.0)

        if 'pid' in h5.File(self.path, 'r'):
            self.raw_y = h5.File(self.path, 'r')['pid'][rank:int(self.nevts):size]
        else:
            self.raw_y = self.get_dimass(self.jet)

        self.y = self.prep_mjj(self.raw_y)

        self.mask = self.X[:, :, :, 2] != 0
        self.batch_size = batch_size

        self.num_part = self.X.shape[2]
        self.num_pad = 6
        self.num_feat = self.X.shape[3] + self.num_pad  # missing inputs
        self.num_jet = self.jet.shape[2]
        self.num_classes = 1
        self.steps_per_epoch = None
        self.files = [path]
        self.label = np.zeros((self.y.shape[0], 1))

    def LoadMjjFile(self, folder, file_name, use_SR, mjjmin=2300, mjjmax=5000):
        with h5.File(os.path.join(folder, file_name), "r") as h5f:
            mjj = h5f['mjj'][:]

        mask = self.get_mjj_mask(mjj, use_SR, mjjmin, mjjmax)
        mjj = self.prep_mjj(mjj)
        return mjj[mask]

    def prep_mjj(self, mjj, mjjmin=2300, mjjmax=5000):
        new_mjj = (mjj - mjjmin) / (mjjmax - mjjmin)
        # new_mjj = (np.log(mjj) - np.log(mjjmin))/(np.log(mjjmax) - np.log(mjjmin))
        new_mjj = 2 * new_mjj - 1.0
        new_mjj = np.stack([new_mjj, np.ones_like(new_mjj)], -1)
        return new_mjj.astype(np.float32)

    def revert_mjj(self, mjj, mjjmin=2300, mjjmax=5000):
        x = (mjj[:, 0] + 1.0) / 2.0
        x = x * (mjjmax - mjjmin) + mjjmin
        return x
        logmin = np.log(mjjmin)
        logmax = np.log(mjjmax)
        x = mjj * (logmax - logmin) + logmin
        return np.exp(x)

    def get_dimass(self, jets):
        jet_e = np.sqrt(jets[:, 0, 3] ** 2 + jets[:, 0, 0] ** 2 * np.cosh(jets[:, 0, 1]) ** 2)
        jet_e += np.sqrt(jets[:, 1, 3] ** 2 + jets[:, 1, 0] ** 2 * np.cosh(jets[:, 1, 1]) ** 2)
        jet_px = jets[:, 0, 0] * np.cos(jets[:, 0, 2]) + jets[:, 1, 0] * np.cos(jets[:, 1, 2])
        jet_py = jets[:, 0, 0] * np.sin(jets[:, 0, 2]) + jets[:, 1, 0] * np.sin(jets[:, 1, 2])
        jet_pz = jets[:, 0, 0] * np.sinh(jets[:, 0, 1]) + jets[:, 1, 0] * np.sinh(jets[:, 1, 1])
        mjj = np.sqrt(np.abs(jet_px ** 2 + jet_py ** 2 + jet_pz ** 2 - jet_e ** 2))
        return mjj

    def get_mjj_mask(self, mjj, use_SR, mjjmin, mjjmax):
        if use_SR:
            mask_region = (mjj > 3300) & (mjj < 3700)
        else:
            mask_region = ((mjj < 3300) & (mjj > mjjmin)) | ((mjj > 3700) & (mjj < mjjmax))
        return mask_region

    def pad(self, x, num_pad):
        return np.pad(x, pad_width=((0, 0), (0, 0), (0, 0), (0, num_pad)),
                      mode='constant', constant_values=0)

    def make_eval_data(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)

        tf_zip = tf.data.Dataset.from_tensor_slices(
            {'input_features': X,
             'input_points': X[:, :, :, :2],
             'input_mask': self.mask.astype(np.float32),
             'input_jet': jet,
             'input_mass': self.y[:, 0],
             'input_time': np.zeros((self.jet.shape[0], 2, 1)), })

        return tf_zip.cache().batch(self.batch_size).prefetch(tf.data.AUTOTUNE), self.label

    def add_noise(self, x):
        # Add noise to the jet multiplicity
        noise = np.random.uniform(-0.5, 0.5, x.shape[0])
        x[:, :, -1] += noise[:, None]
        return x

    def make_tfdata(self, classification=False):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.add_noise(self.jet)
        jet = self.preprocess_jet(jet).astype(np.float32)
        tf_zip = tf.data.Dataset.from_tensor_slices(
            {'input_features': X,
             'input_points': X[:, :, :, :2],
             'input_mask': self.mask.astype(np.float32),
             'input_mass': self.y[:, 0],
             'input_jet': jet})

        if classification:
            tf_y = tf.data.Dataset.from_tensor_slices(np.concatenate([self.label, self.w], -1))
        else:
            tf_y = tf.data.Dataset.from_tensor_slices(self.y)
        del self.X, self.y, self.mask
        gc.collect()

        return tf.data.Dataset.zip((tf_zip, tf_y)).cache().shuffle(self.batch_size * 100).batch(
            self.batch_size).prefetch(tf.data.AUTOTUNE)

    def combine(self, datasets, use_weights=False):
        for dataset in datasets:
            self.nevts += dataset.nevts
            self.X = np.concatenate([self.X, dataset.X], 0)
            self.mask = np.concatenate([self.mask, dataset.mask], 0)
            self.jet = np.concatenate([self.jet, dataset.jet], 0)
            self.label = np.concatenate([self.label, np.ones((dataset.y.shape[0], 1))], 0)
            self.y = np.concatenate([self.y, dataset.y], 0)
            if use_weights:
                self.w = np.concatenate([self.w, np.ones((dataset.y.shape[0], 1))], 0)
        if use_weights:
            self.X, self.mask, self.jet, self.label, self.y, self.w = shuffle(
                self.X, self.mask, self.jet, self.label, self.y, self.w)
        else:
            self.X, self.mask, self.jet, self.label, self.y = shuffle(self.X, self.mask, self.jet, self.label, self.y)

        # Update parameters
        # self.steps_per_epoch = int(self.nevts//self.size//self.batch_size)

    def data_from_file(self, file_path):
        with h5.File(file_path, 'r') as file:
            data_chunk = file['data'][:]
            N, J, P, F = data_chunk.shape
            mask_chunk = data_chunk[:, :, :, 2] != 0

            jet_chunk = file['jet'][:]
            label_chunk = self.get_dimass(jet_chunk)

            data_chunk = self.preprocess(data_chunk, mask_chunk)
            data_chunk = self.pad(data_chunk, num_pad=self.num_pad)
            jet_chunk = self.preprocess_jet(jet_chunk)
            points_chunk = data_chunk[:, :, :, :2]
            data_chunk = data_chunk.reshape(N * J, P, -1)
            jet_chunk = jet_chunk.reshape(N * J, -1)

        return [data_chunk, points_chunk, mask_chunk, jet_chunk], label_chunk

    def preprocess_jet(self, x):
        # Transform phi from uniform to gaussian
        new_x = copy.deepcopy(x)
        new_x[:, :, 2] = norm.ppf(0.5 * (1.0 + x[:, :, 2] / np.pi))
        return (new_x - self.mean_jet) / self.std_jet

    def preprocess(self, x, mask):
        num_feat = x.shape[-1]
        return mask[:, :, :, None] * (x[:, :, :, :num_feat] - self.mean_part[:num_feat]) / self.std_part[:num_feat]

    def revert_preprocess(self, x, mask):
        num_feat = x.shape[-1]

        new_part = mask[:, :, :, None] * (x[:, :, :, :num_feat] * self.std_part[:num_feat] + self.mean_part[:num_feat])
        # log pt rel should always be negative or 0
        new_part[:, :, :, 2] = np.minimum(new_part[:, :, :, 2], 0.0)
        return new_part

    def revert_preprocess_jet(self, x):
        new_x = self.std_jet * x + self.mean_jet
        # Recover phi
        new_x[:, :, 2] = np.pi * (2 * norm.cdf(new_x[:, :, 2]) - 1.0)
        new_x[:, :, 2] = np.clip(new_x[:, :, 2], -np.pi, np.pi)
        # Convert multiplicity back into integers
        new_x[:, :, -1] = np.round(new_x[:, :, -1])
        new_x[:, :, -1] = np.clip(new_x[:, :, -1], 2, self.num_part)
        return new_x


class TopDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.load_data(path, batch_size, rank, size)
        self.num_pad = 6
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs

        self.y = np.identity(2)[self.y.astype(np.int32)]
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class ToyDataLoader(DataLoader):
    def __init__(self, nevts, batch_size=512, rank=0, size=1):
        super().__init__(nevts, batch_size, rank, size)

        self.nevts = nevts
        self.X = np.concatenate([
            np.random.normal(loc=0.0, scale=1.0, size=(self.nevts, 15, 13)),
            np.random.normal(loc=1.0, scale=1.0, size=(self.nevts, 15, 13))])
        self.jet = np.concatenate([
            np.random.normal(loc=0.0, scale=1.0, size=(self.nevts, 4)),
            np.random.normal(loc=1.0, scale=1.0, size=(self.nevts, 4))])
        self.mask = self.X[:, :, 2] != 0
        self.y = np.concatenate([np.ones((self.nevts)), np.zeros((self.nevts))])
        self.num_part = self.X.shape[1]
        self.num_jet = self.jet.shape[1]

        self.num_pad = 0
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs

        # one hot label
        self.y = np.identity(2)[self.y.astype(np.int32)]
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = None


class TauDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1, nevts=None):
        super().__init__(path, batch_size, rank, size)

        self.mean_part = [0.0, 0.0, -4.68198519e-02, 2.20178221e-01,
                          -7.48168704e-02, 2.56480441e-01, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.std_part = [0.03927566, 0.04606768, 0.25982114,
                         0.82466037, 0.7541279, 0.86455974, 1.0,
                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.mean_jet = [6.16614813e+01, 2.05619964e-03, 3.52885518e+00, 4.28755680e+00]
        self.std_jet = [34.22578952, 0.68952567, 4.54982729, 3.20547624]

        self.load_data(path, batch_size, rank, size, nevts=nevts)

        self.num_pad = 0
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs

        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class AtlasDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1, is_small=False):
        super().__init__(path, batch_size, rank, size)
        self.mean_jet = [1.73933684e+03, 4.94380870e-04, 2.21667582e+02, 5.52376512e+01]
        self.std_jet = [9.75164004e+02, 8.31232765e-01, 2.03672420e+02, 2.51242747e+01]

        self.path = path
        if is_small:
            self.nevts = int(4e6)
        else:
            self.nevts = h5.File(self.path, 'r')['data'].shape[0]

        self.X = h5.File(self.path, 'r')['data'][rank:self.nevts:size]
        self.y = h5.File(self.path, 'r')['pid'][rank:self.nevts:size]
        self.w = h5.File(self.path, 'r')['weights'][rank:self.nevts:size]
        self.jet = h5.File(self.path, 'r')['jet'][rank:self.nevts:size]
        self.mask = self.X[:, :, 2] != 0

        self.batch_size = batch_size

        self.num_part = self.X.shape[1]
        self.num_pad = 6

        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_jet = self.jet.shape[1]
        self.num_classes = 1
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]

    def make_tfdata(self):
        X = self.preprocess(self.X, self.mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(self.jet).astype(np.float32)
        tf_zip = tf.data.Dataset.from_tensor_slices(
            {'input_features': X,
             'input_points': X[:, :, :2],
             'input_mask': self.mask.astype(np.float32),
             'input_jet': jet})

        tf_y = tf.data.Dataset.from_tensor_slices(np.stack([self.y, self.w], -1))

        del self.X, self.y, self.mask
        gc.collect()

        return tf.data.Dataset.zip((tf_zip, tf_y)).cache().shuffle(self.batch_size * 100).batch(
            self.batch_size).prefetch(tf.data.AUTOTUNE)


class H1DataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.mean_part = [0.031, 0.0, -0.10,
                          -0.23, -0.10, 0.27, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.std_part = [0.35, 0.35, 0.178,
                         1.2212526, 0.169, 1.17, 1.0,
                         1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        self.mean_jet = [19.15986358, 0.57154217, 6.00354102, 11.730992]
        self.std_jet = [9.18613789, 0.80465287, 2.99805704, 5.14910232]

        self.load_data(path, batch_size, rank, size)

        self.y = np.identity(2)[self.y.astype(np.int32)]
        self.num_pad = 5
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class OmniDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.mean_jet = [2.25826286e+02, 1.25739745e-03, 1.83963520e+01, 1.88828832e+01]
        self.std_jet = [90.39824296, 1.34598289, 10.73467645, 8.45697634]

        self.path = path
        self.X = h5.File(self.path, 'r')['reco'][rank::size]
        self.Y = h5.File(self.path, 'r')['gen'][rank::size]

        self.weight = np.ones(self.X.shape[0])

        self.nevts = h5.File(self.path, 'r')['reco'].shape[0]
        self.num_part = self.X.shape[1]
        self.num_pad = 0

        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_jet = 4
        self.num_classes = 1
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]

        self.reco = self.get_inputs(self.X, h5.File(self.path, 'r')['reco_jets'][rank::size])
        self.gen = self.get_inputs(self.Y, h5.File(self.path, 'r')['gen_jets'][rank::size])
        self.high_level_reco = h5.File(self.path, 'r')['reco_subs'][rank::size]
        self.high_level_gen = h5.File(self.path, 'r')['gen_subs'][rank::size]

    def get_inputs(self, X, jet):
        mask = X[:, :, 2] != 0

        time = np.zeros((mask.shape[0], 1))  # classifier gets time always 0
        # Preprocess and pad
        X = self.preprocess(X, mask).astype(np.float32)
        X = self.pad(X, num_pad=self.num_pad)
        jet = self.preprocess_jet(jet).astype(np.float32)
        coord = X[:, :, :2]
        return [X, coord, mask, jet, time]

    def data_from_file(self, file_path):
        with h5.File(file_path, 'r') as file:
            X = h5.File(file_path, 'r')['reco'][:]
            reco = self.get_inputs(X, h5.File(file_path, 'r')['reco_jets'][:])
            label_chunk = np.ones(X.shape[0])

        return reco, label_chunk


class QGDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.load_data(path, batch_size, rank, size)
        self.y = np.identity(2)[self.y.astype(np.int32)]
        self.num_pad = 0
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class CMSQGDataLoader(DataLoader):
    def __init__(self, path, batch_size=512, rank=0, size=1):
        super().__init__(path, batch_size, rank, size)

        self.load_data(path, batch_size, rank, size)
        self.y = np.identity(2)[self.y.astype(np.int32)]
        self.num_pad = 0
        self.num_feat = self.X.shape[2] + self.num_pad  # missing inputs
        self.num_classes = self.y.shape[1]
        self.steps_per_epoch = None  # will pass none, otherwise needs to add repeat to tf data
        self.files = [path]


class JetClassDataLoader(DataLoader):
    def __init__(self, path,
                 batch_size=512, rank=0, size=1, chunk_size=5000, **kwargs):
        super().__init__(path, batch_size, rank, size)
        self.chunk_size = chunk_size

        all_files = [os.path.join(self.path, f) for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
        self.files = np.array_split(all_files, self.size)[self.rank]

        self.get_stats(all_files)

    def get_stats(self, file_list):
        # Will assume each file is 100k long
        self.nevts = len(file_list) * 100000 // 5
        self.num_part = h5.File(file_list[0], 'r')['data'].shape[1]
        self.num_feat = h5.File(file_list[0], 'r')['data'].shape[2]
        self.num_jet = 4  # hardcoded for convenience
        self.num_classes = h5.File(file_list[0], 'r')['pid'].shape[1]
        self.steps_per_epoch = self.nevts // self.size // self.batch_size
        self.num_pad = 0

    def single_file_generator(self, file_path):
        with h5.File(file_path, 'r') as file:
            data_size = file['data'].shape[0]
            for start in range(0, data_size, self.chunk_size):
                end = min(start + self.chunk_size, data_size)
                jet_chunk = file['jet'][start:end]
                mask_particle = jet_chunk[:, -1] > 1
                jet_chunk = jet_chunk[mask_particle]
                data_chunk = file['data'][start:end].astype(np.float32)
                data_chunk = data_chunk[mask_particle]
                mask_chunk = data_chunk[:, :, 2] != 0

                label_chunk = file['pid'][start:end]
                label_chunk = label_chunk[mask_particle]
                data_chunk = self.preprocess(data_chunk, mask_chunk).astype(np.float32)
                jet_chunk = self.preprocess_jet(jet_chunk).astype(np.float32)
                points_chunk = data_chunk[:, :, :2]
                for j in range(data_chunk.shape[0]):
                    yield ({
                               'input_features': data_chunk[j],
                               'input_points': points_chunk[j],
                               'input_mask': mask_chunk[j],
                               'input_jet': jet_chunk[j]},
                           label_chunk[j])

    def interleaved_file_generator(self):
        random.shuffle(self.files)
        generators = [self.single_file_generator(fp) for fp in self.files]
        round_robin_generators = itertools.cycle(generators)

        while True:
            try:
                next_gen = next(round_robin_generators)
                yield next(next_gen)
            except StopIteration:
                break

    def make_tfdata(self):
        dataset = tf.data.Dataset.from_generator(
            self.interleaved_file_generator,
            output_signature=(
                {'input_features': tf.TensorSpec(shape=(self.num_part, self.num_feat), dtype=tf.float32),
                 'input_points': tf.TensorSpec(shape=(self.num_part, 2), dtype=tf.float32),
                 'input_mask': tf.TensorSpec(shape=(self.num_part), dtype=tf.float32),
                 'input_jet': tf.TensorSpec(shape=(self.num_jet), dtype=tf.float32)},
                tf.TensorSpec(shape=(self.num_classes), dtype=tf.int64)
            ))
        return dataset.shuffle(self.batch_size * 50).repeat().batch(self.batch_size).prefetch(tf.data.AUTOTUNE)


class PythiaQGDataLoader:
    """
    Multi-file loader for the EnergyFlow/Pythia quark-gluon NPZ dataset.

    Expected NPZ particle representation:
        X[..., 0] = pt
        X[..., 1] = rapidity
        X[..., 2] = phi
        X[..., 3] = PDG ID

    Final particle-level features (12):
        part_deta
        part_dphi
        log_part_pt_rel
        log_part_pt
        log_part_e_rel
        log_part_e
        part_hyp
        part_charge
        part_isChargedHadron
        part_isPion
        part_isKaon
        part_isProton

    Final jet-level features (7):
        jet_pt
        jet_eta
        jet_mass
        NConstituents
        NPions
        NKaons
        NProtons

    Only the charged-hadron and pion/kaon/proton PID flags are used
    in this Pythia loader, matching the planned ALICE real-data feature set.

    Notes
    -----
    * The first 9 particle features follow the original OmniLearn
      feature ordering wherever applicable.
    * The first 4 jet features use the original OmniLearn normalization.
    * NPions/NKaons/NProtons are scaled by max_num_particles before being
      passed to the network.
    * Pion/kaon/proton flags here are generator-truth flags from PDG IDs.
      They must not be interpreted as detector-level TPC/TOF PID.
    """

    def __init__(
            self,
            path,
            split="train",
            batch_size=16,
            rank=0,
            size=1,
            max_num_particles=150,
            chunk_size=4096,
    ):
        import glob
        import re

        self.path = path
        self.split = split
        self.batch_size = batch_size
        self.rank = rank
        self.size = size
        self.max_num_particles = max_num_particles
        self.chunk_size = chunk_size

        self.particle_feature_names = [
            "part_deta",
            "part_dphi",
            "log_part_pt_rel",
            "log_part_pt",
            "log_part_e_rel",
            "log_part_e",
            "part_hyp",
            "part_charge",
            "part_isChargedHadron",
            "part_isPion",
            "part_isKaon",
            "part_isProton",
        ]

        self.jet_feature_names = [
            "jet_pt",
            "jet_eta",
            "jet_mass",
            "NConstituents",
            "NPions",
            "NKaons",
            "NProtons",
        ]

        self.num_feat = len(self.particle_feature_names)
        self.num_jet = len(self.jet_feature_names)
        self.num_classes = 2

        self.pythia_mean_part = np.asarray(
            [
                0.0,
                0.0,
                -0.0278,
                1.8999407,
                -0.027,
                2.244736,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        self.pythia_std_part = np.asarray(
            [
                0.215,
                0.215,
                0.070,
                1.2212526,
                0.069,
                1.2334691,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dtype=np.float32,
        )

        self.pythia_mean_jet_base = np.asarray(
            [
                6.18224920e02,
                0.0,
                1.2064709e02,
                3.94133173e01,
            ],
            dtype=np.float32,
        )

        self.pythia_std_jet_base = np.asarray(
            [
                106.71761,
                0.88998157,
                40.196922,
                15.096386,
            ],
            dtype=np.float32,
        )

        all_files = glob.glob(
            os.path.join(path, "QG_jets*.npz")
        )

        if len(all_files) == 0:
            raise FileNotFoundError(
                "\nNo QG_jets*.npz files found in:\n"
                f"{path}"
            )

        def get_file_number(filename):
            basename = os.path.basename(filename)

            if basename == "QG_jets.npz":
                return 0

            match = re.search(
                r"QG_jets_(\d+)\.npz$",
                basename,
            )

            if match:
                return int(match.group(1))

            return 999999

        all_files = sorted(
            all_files,
            key=get_file_number,
        )

        print()
        print("=" * 70)
        print("PYTHIA Q/G DATASET")
        print("=" * 70)
        print(f"Dataset directory: {path}")
        print(f"Found files:       {len(all_files)}")

        for i, filename in enumerate(all_files):
            print(
                f"  [{i:02d}] "
                f"{os.path.basename(filename)}"
            )

        # ----------------------------------------------------
        # Train / validation / test split
        #
        # 20 standard files:
        #   0..15  train
        #   16..17 validation
        #   18..19 test
        # ----------------------------------------------------

        if len(all_files) >= 20:
            train_files = all_files[:16]
            val_files = all_files[16:18]
            test_files = all_files[18:20]
        else:
            n_files = len(all_files)

            n_train = max(
                1,
                int(0.8 * n_files),
            )
            n_val = max(
                1,
                int(0.1 * n_files),
            )

            train_files = all_files[:n_train]
            val_files = all_files[
                        n_train:n_train + n_val
                        ]
            test_files = all_files[
                         n_train + n_val:
                         ]

        if split == "train":
            split_files = train_files
        elif split in ["val", "validation"]:
            split_files = val_files
        elif split == "test":
            split_files = test_files
        else:
            raise ValueError(
                "split must be one of: "
                "'train', 'val', 'test'. "
                f"Got: {split}"
            )

        if len(split_files) == 0:
            raise RuntimeError(
                f"No files available for split='{split}'"
            )

        self.files = split_files[rank::size]

        if len(self.files) == 0:
            raise RuntimeError(
                f"No files assigned to rank={rank}, "
                f"size={size}, split={split}"
            )

        print()
        print(
            f"{split.upper()} files "
            f"for rank {rank}/{size}:"
        )

        for filename in self.files:
            print(
                "  ",
                os.path.basename(filename),
            )

        first_file = self.files[0]

        with np.load(
                first_file,
                allow_pickle=False,
        ) as npz:

            print()
            print("NPZ keys:", npz.files)

            if "X" in npz.files:
                self.particle_key = "X"
            elif "particles" in npz.files:
                self.particle_key = "particles"
            else:
                raise KeyError(
                    "Cannot find particle array. "
                    f"Available keys: {npz.files}"
                )

            if "y" in npz.files:
                self.label_key = "y"
            elif "labels" in npz.files:
                self.label_key = "labels"
            elif "label" in npz.files:
                self.label_key = "label"
            else:
                raise KeyError(
                    "Cannot find labels. "
                    f"Available keys: {npz.files}"
                )

            raw_shape = npz[
                self.particle_key
            ].shape

        if len(raw_shape) != 3:
            raise ValueError(
                "Expected particle array with shape "
                "(N_jets, N_particles, N_features).\n"
                f"Got: {raw_shape}"
            )

        if raw_shape[2] < 4:
            raise ValueError(
                "Expected at least four particle columns:\n"
                "pt, rapidity, phi, pdgid\n"
                f"Got shape: {raw_shape}"
            )

        self.num_part = int(max_num_particles)

        if self.num_part <= 0:
            raise ValueError(
                f"max_num_particles must be > 0, got {self.num_part}"
            )

        self.nevts = 0

        for filename in self.files:
            with np.load(
                    filename,
                    allow_pickle=False,
            ) as npz:
                self.nevts += len(
                    npz[self.label_key]
                )

        self.steps_per_epoch = max(
            1,
            self.nevts // self.batch_size,
        )

        print()
        print("=" * 70)
        print("PythiaQGDataLoader configuration")
        print("=" * 70)
        print(f"split:              {self.split}")
        print(f"events:             {self.nevts}")
        print(f"max particles:      {self.num_part}")
        print(f"particle features:  {self.num_feat}")
        print(f"jet features:       {self.num_jet}")
        print(f"classes:            {self.num_classes}")
        print(f"batch size:         {self.batch_size}")
        print(f"steps per epoch:    {self.steps_per_epoch}")

        print()
        print("Particle features:")
        for i, name in enumerate(
                self.particle_feature_names
        ):
            print(f"  [{i}] {name}")

        print()
        print("Jet features:")
        for i, name in enumerate(
                self.jet_feature_names
        ):
            print(f"  [{i}] {name}")

        print("=" * 70)

    @staticmethod
    def _particle_mass_from_pdgid(pdgid):
        """
        Approximate rest masses [GeV] for stable/common final-state
        particles in the Pythia Q/G dataset. Unknown IDs are treated
        as massless.

        This avoids adding an EnergyFlow runtime dependency to utils.py.
        """
        abs_pid = np.abs(
            np.asarray(pdgid, dtype=np.int64)
        )

        mass = np.zeros(
            abs_pid.shape,
            dtype=np.float32,
        )

        masses = {
            11: 0.00051099895,
            13: 0.1056583755,
            22: 0.0,
            111: 0.1349768,
            130: 0.497611,
            211: 0.13957039,
            310: 0.497611,
            311: 0.497611,
            321: 0.493677,
            2112: 0.9395654205,
            2212: 0.9382720882,
        }

        for pid, value in masses.items():
            mass[abs_pid == pid] = value

        return mass

    @staticmethod
    def _particle_charge_from_pdgid(pdgid):
        """
        Electric charge in units of |e| for common stable particles.

        Hadrons:
            pi+/-, K+/-, p/pbar -> sign(PDG ID)

        Leptons:
            e-/e+, mu-/mu+ -> -sign(PDG ID)

        Neutral/unknown particles -> 0.
        """
        pid = np.asarray(
            pdgid,
            dtype=np.int64,
        )
        abs_pid = np.abs(pid)

        charge = np.zeros(
            pid.shape,
            dtype=np.float32,
        )

        charged_hadron_mask = (
                (abs_pid == 211)
                | (abs_pid == 321)
                | (abs_pid == 2212)
        )

        charged_lepton_mask = (
                (abs_pid == 11)
                | (abs_pid == 13)
        )

        charge[charged_hadron_mask] = np.sign(
            pid[charged_hadron_mask]
        ).astype(np.float32)

        charge[charged_lepton_mask] = -np.sign(
            pid[charged_lepton_mask]
        ).astype(np.float32)

        return charge

    @staticmethod
    def _wrap_delta_phi(delta_phi):
        """Wrap delta phi to [-pi, pi)."""
        return (
                delta_phi + np.pi
        ) % (2.0 * np.pi) - np.pi

    def _build_four_vectors(
            self,
            pt,
            rapidity,
            phi,
            pdgid,
    ):
        """
        Convert (pt, rapidity, phi, PDG ID) to
        (E, px, py, pz), using a small PDG mass lookup.
        """
        mass = self._particle_mass_from_pdgid(
            pdgid
        ).astype(np.float32)

        transverse_mass = np.sqrt(
            np.maximum(
                pt * pt + mass * mass,
                0.0,
            )
        ).astype(np.float32)

        energy = (
                transverse_mass
                * np.cosh(rapidity)
        ).astype(np.float32)

        px = (
                pt * np.cos(phi)
        ).astype(np.float32)

        py = (
                pt * np.sin(phi)
        ).astype(np.float32)

        pz = (
                transverse_mass
                * np.sinh(rapidity)
        ).astype(np.float32)

        return (
            energy,
            px,
            py,
            pz,
        )

    def _process_chunk(
            self,
            raw,
            labels,
    ):
        raw = np.asarray(raw)

        full_pt = raw[
            ..., 0
        ].astype(np.float32)

        full_rapidity = raw[
            ..., 1
        ].astype(np.float32)

        full_phi = raw[
            ..., 2
        ].astype(np.float32)

        full_pdgid = raw[
            ..., 3
        ].astype(np.int64)

        full_mask = full_pt > 0

        (
            full_energy,
            full_px,
            full_py,
            full_pz,
        ) = self._build_four_vectors(
            full_pt,
            full_rapidity,
            full_phi,
            full_pdgid,
        )

        full_mask_float = full_mask.astype(
            np.float32
        )

        full_energy *= full_mask_float
        full_px *= full_mask_float
        full_py *= full_mask_float
        full_pz *= full_mask_float

        jet_e = np.sum(
            full_energy,
            axis=1,
        ).astype(np.float32)

        jet_px = np.sum(
            full_px,
            axis=1,
        ).astype(np.float32)

        jet_py = np.sum(
            full_py,
            axis=1,
        ).astype(np.float32)

        jet_pz = np.sum(
            full_pz,
            axis=1,
        ).astype(np.float32)

        jet_pt = np.sqrt(
            np.maximum(
                jet_px * jet_px
                + jet_py * jet_py,
                0.0,
            )
        ).astype(np.float32)

        jet_phi = np.arctan2(
            jet_py,
            jet_px,
        ).astype(np.float32)

        jet_p = np.sqrt(
            np.maximum(
                jet_px * jet_px
                + jet_py * jet_py
                + jet_pz * jet_pz,
                0.0,
            )
        ).astype(np.float32)

        # Pseudorapidity, matching the jet_eta quantity
        # available in reconstructed ALICE jets.
        jet_eta = np.zeros_like(
            jet_pt,
            dtype=np.float32,
        )

        valid_jet_pt = jet_pt > 0

        jet_eta[
            valid_jet_pt
        ] = np.arcsinh(
            jet_pz[valid_jet_pt]
            / jet_pt[valid_jet_pt]
        ).astype(np.float32)

        jet_mass2 = (
                jet_e * jet_e
                - jet_p * jet_p
        )

        jet_mass = np.sqrt(
            np.maximum(
                jet_mass2,
                0.0,
            )
        ).astype(np.float32)

        abs_full_pdgid = np.abs(
            full_pdgid
        )

        n_constituents = np.sum(
            full_mask,
            axis=1,
        ).astype(np.float32)

        n_pions = np.sum(
            (abs_full_pdgid == 211)
            & full_mask,
            axis=1,
        ).astype(np.float32)

        n_kaons = np.sum(
            (abs_full_pdgid == 321)
            & full_mask,
            axis=1,
        ).astype(np.float32)

        n_protons = np.sum(
            (abs_full_pdgid == 2212)
            & full_mask,
            axis=1,
        ).astype(np.float32)

        # ====================================================
        # JET FEATURES
        #
        # Physical/raw:
        #   jet_pt, jet_eta, jet_mass,
        #   NConstituents, NPions, NKaons, NProtons
        #
        # Network input:
        #   first 4 -> original OmniLearn z-score
        #   last 3  -> divide by max_num_particles
        # ====================================================

        jet_raw = np.stack(
            [
                jet_pt,
                jet_eta,
                jet_mass,
                n_constituents,
                n_pions,
                n_kaons,
                n_protons,
            ],
            axis=-1,
        ).astype(np.float32)

        jet = np.zeros_like(
            jet_raw,
            dtype=np.float32,
        )

        jet[:, :4] = (
                             jet_raw[:, :4]
                             - self.pythia_mean_jet_base[
                               None,
                               :,
                               ]
                     ) / self.pythia_std_jet_base[
                         None,
                         :,
                         ]

        pid_count_scale = float(
            self.max_num_particles
        )

        if pid_count_scale <= 0:
            pid_count_scale = 1.0

        jet[:, 4:] = (
                jet_raw[:, 4:]
                / pid_count_scale
        )

        jet = np.nan_to_num(
            jet,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

        n_keep = min(
            raw.shape[1],
            self.num_part,
        )

        selected = raw[
                   :,
                   :n_keep,
                   :
                   ]

        pt = selected[
            ..., 0
        ].astype(np.float32)

        rapidity = selected[
            ..., 1
        ].astype(np.float32)

        phi = selected[
            ..., 2
        ].astype(np.float32)

        pdgid = selected[
            ..., 3
        ].astype(np.int64)

        mask = pt > 0
        mask_float = mask.astype(
            np.float32
        )

        abs_pdgid = np.abs(
            pdgid
        )

        (
            particle_energy,
            particle_px,
            particle_py,
            particle_pz,
        ) = self._build_four_vectors(
            pt,
            rapidity,
            phi,
            pdgid,
        )

        particle_energy *= mask_float
        particle_px *= mask_float
        particle_py *= mask_float
        particle_pz *= mask_float

        particle_eta = np.zeros_like(
            pt,
            dtype=np.float32,
        )

        valid_particle_pt = pt > 0

        particle_eta[
            valid_particle_pt
        ] = np.arcsinh(
            particle_pz[valid_particle_pt]
            / pt[valid_particle_pt]
        ).astype(np.float32)

        jet_eta_sign = np.where(
            jet_eta >= 0.0,
            1.0,
            -1.0,
        ).astype(np.float32)

        part_deta = (
                            particle_eta
                            - jet_eta[:, None]
                    ) * jet_eta_sign[:, None]

        part_deta = part_deta.astype(
            np.float32
        )

        part_dphi = self._wrap_delta_phi(
            phi
            - jet_phi[:, None]
        ).astype(np.float32)

        safe_jet_pt = np.maximum(
            jet_pt[:, None],
            1.0e-6,
        )

        pt_rel_argument = (
                1.0
                - pt / safe_jet_pt
        )

        pt_rel_argument = np.maximum(
            pt_rel_argument,
            1.0e-6,
        )

        log_part_pt_rel = np.log(
            pt_rel_argument
        ).astype(np.float32)

        log_part_pt = np.zeros_like(
            pt,
            dtype=np.float32,
        )

        log_part_pt[
            mask
        ] = np.log(
            np.maximum(
                pt[mask],
                1.0e-6,
            )
        ).astype(np.float32)

        safe_jet_e = np.maximum(
            jet_e[:, None],
            1.0e-6,
        )

        e_rel_argument = (
                1.0
                - particle_energy / safe_jet_e
        )

        e_rel_argument = np.maximum(
            e_rel_argument,
            1.0e-6,
        )

        log_part_e_rel = np.log(
            e_rel_argument
        ).astype(np.float32)

        log_part_e = np.zeros_like(
            particle_energy,
            dtype=np.float32,
        )

        positive_energy = (
                particle_energy > 0
        )

        log_part_e[
            positive_energy
        ] = np.log(
            np.maximum(
                particle_energy[
                    positive_energy
                ],
                1.0e-6,
            )
        ).astype(np.float32)

        part_hyp = np.hypot(
            part_deta,
            part_dphi,
        ).astype(np.float32)

        part_charge = self._particle_charge_from_pdgid(
            pdgid
        ).astype(np.float32)

        part_isChargedHadron = (
                (abs_pdgid == 211)
                | (abs_pdgid == 321)
                | (abs_pdgid == 2212)
        ).astype(np.float32)

        part_isPion = (
                abs_pdgid == 211
        ).astype(np.float32)

        part_isKaon = (
                abs_pdgid == 321
        ).astype(np.float32)

        part_isProton = (
                abs_pdgid == 2212
        ).astype(np.float32)

        part_charge *= mask_float
        part_isChargedHadron *= mask_float
        part_isPion *= mask_float
        part_isKaon *= mask_float
        part_isProton *= mask_float

        particles = np.stack(
            [
                part_deta,
                part_dphi,
                log_part_pt_rel,
                log_part_pt,
                log_part_e_rel,
                log_part_e,
                part_hyp,
                part_charge,
                part_isChargedHadron,
                part_isPion,
                part_isKaon,
                part_isProton,
            ],
            axis=-1,
        ).astype(np.float32)

        particles = np.nan_to_num(
            particles,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        particles = (
                            particles
                            - self.pythia_mean_part[
                              None,
                              None,
                              :,
                              ]
                    ) / self.pythia_std_part[
                        None,
                        None,
                        :,
                        ]

        particles *= mask_float[
            ...,
            None,
        ]

        points = particles[
                 ...,
                 :2,
                 ].astype(np.float32)

        if n_keep < self.num_part:
            pad_n = self.num_part - n_keep

            particles = np.pad(
                particles,
                ((0, 0), (0, pad_n), (0, 0)),
                mode="constant",
                constant_values=0,
            )

            points = np.pad(
                points,
                ((0, 0), (0, pad_n), (0, 0)),
                mode="constant",
                constant_values=0,
            )

            mask_float = np.pad(
                mask_float,
                ((0, 0), (0, pad_n)),
                mode="constant",
                constant_values=0,
            )

        if particles.shape[1:] != (self.num_part, self.num_feat):
            raise RuntimeError(
                "Pythia particle tensor has wrong shape: "
                f"{particles.shape}; expected (*, {self.num_part}, {self.num_feat})"
            )

        if points.shape[1:] != (self.num_part, 2):
            raise RuntimeError(
                "Pythia point tensor has wrong shape: "
                f"{points.shape}; expected (*, {self.num_part}, 2)"
            )

        if mask_float.shape[1:] != (self.num_part,):
            raise RuntimeError(
                "Pythia mask tensor has wrong shape: "
                f"{mask_float.shape}; expected (*, {self.num_part})"
            )

        labels = np.asarray(
            labels
        ).reshape(-1)

        labels = labels.astype(
            np.int32
        )

        if np.any(
                (labels != 0)
                & (labels != 1)
        ):
            raise ValueError(
                "Pythia Q/G labels must be 0 or 1. "
                f"Found: {np.unique(labels)}"
            )

        labels_onehot = np.eye(
            2,
            dtype=np.float32,
        )[labels]

        return (
            particles.astype(np.float32),
            points.astype(np.float32),
            mask_float.astype(np.float32),
            jet.astype(np.float32),
            labels_onehot.astype(np.float32),
        )

    def single_file_generator(
            self,
            file_path,
    ):
        print(
            f"Reading {self.split}: "
            f"{os.path.basename(file_path)}"
        )

        with np.load(
                file_path,
                allow_pickle=False,
        ) as npz:

            raw = npz[
                self.particle_key
            ]

            labels = npz[
                self.label_key
            ]

            n_events = len(labels)

            for start in range(
                    0,
                    n_events,
                    self.chunk_size,
            ):
                end = min(
                    start + self.chunk_size,
                    n_events,
                )

                raw_chunk = raw[
                            start:end
                            ]

                label_chunk = labels[
                              start:end
                              ]

                (
                    particles,
                    points,
                    mask,
                    jet,
                    labels_onehot,
                ) = self._process_chunk(
                    raw_chunk,
                    label_chunk,
                )

                for i in range(
                        len(labels_onehot)
                ):
                    yield (
                        {
                            "input_features":
                                particles[i],

                            "input_points":
                                points[i],

                            "input_mask":
                                mask[i],

                            "input_jet":
                                jet[i],
                        },
                        labels_onehot[i],
                    )

    def generator(self):
        files = list(
            self.files
        )

        if self.split == "train":
            random.shuffle(
                files
            )

        for file_path in files:
            yield from self.single_file_generator(
                file_path
            )

    def make_tfdata(self):
        dataset = tf.data.Dataset.from_generator(
            self.generator,
            output_signature=(
                {
                    "input_features":
                        tf.TensorSpec(
                            shape=(
                                self.num_part,
                                self.num_feat,
                            ),
                            dtype=tf.float32,
                        ),

                    "input_points":
                        tf.TensorSpec(
                            shape=(
                                self.num_part,
                                2,
                            ),
                            dtype=tf.float32,
                        ),

                    "input_mask":
                        tf.TensorSpec(
                            shape=(
                                self.num_part,
                            ),
                            dtype=tf.float32,
                        ),

                    "input_jet":
                        tf.TensorSpec(
                            shape=(
                                self.num_jet,
                            ),
                            dtype=tf.float32,
                        ),
                },
                tf.TensorSpec(
                    shape=(
                        self.num_classes,
                    ),
                    dtype=tf.float32,
                ),
            ),
        )

        if self.split == "train":
            dataset = dataset.shuffle(
                self.batch_size * 100
            )

        dataset = dataset.repeat()

        dataset = dataset.batch(
            self.batch_size,
            drop_remainder=False,
        )

        dataset = dataset.prefetch(
            tf.data.AUTOTUNE
        )

        return dataset
