# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the log module to log the training and validation 
process of the neural network model.
"""

import time
import datetime
import torch

from collections import defaultdict, deque


# ----------------------------------------------------------------------- #
# class of the metric logger
class MetricLogger(object):
    """Track named metrics and print iteration progress."""

    def __init__(self, delimiter="\t"):
        """
        Initialize the metric collection and separator.
        Args:
        - delimiter (str): Separator between formatted metric values.
        """
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        """Append scalar values to the named meters."""
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        """Look up a named meter or instance attribute."""
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError('"{}" object has no attribute "{}"'.format(
            type(self).__name__, attr))

    def __str__(self):
        """Join the formatted metric values."""
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def add_meter(self, name, meter):
        """Register a meter under a name."""
        self.meters[name] = meter

    def log_every(self, iterable, device, print_freq, header = None):
        """Yield batches while printing timing and metrics."""
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        if torch.cuda.is_available():
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}',
                'max mem: {memory:.0f}'
            ])
        else:
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}'
            ])
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0:
                eta_sec = iter_time.global_avg * (len(iterable) - i)
                eta_str = str(datetime.timedelta(seconds = int(eta_sec)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta = eta_str,
                        meters = str(self),
                        time = str(iter_time), data = str(data_time),
                        memory = torch.cuda.max_memory_allocated(device) / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta = eta_str,
                        meters = str(self),
                        time = str(iter_time), data = str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds = int(total_time)))
        print('{} Total time: {}'.format(header, total_time_str))


# ----------------------------------------------------------------------- #
# Track a series of values and provide access to smoothed values over a
# window or the global series average
class SmoothedValue(object):
    """Track window statistics and a global weighted average."""

    def __init__(self, window_size = 20, fmt = None):
        """
        Initialize the rolling window and totals.
        Args:
        - window_size (int): Maximum number of recent values to retain.
        - fmt (str or None): Format string for reporting statistics.
        """
        if fmt is None:
            fmt = "{value:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen = window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        """Append a value and update its weighted total."""
        self.deque.append(value)
        self.count += n
        self.total += value * n

    @property
    def median(self):
        """Return the median of the rolling window."""
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        """Return the average of the rolling window."""
        d = torch.tensor(list(self.deque), dtype = torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        """Return the average across all observations."""
        return self.total / self.count

    @property
    def max(self):
        """Return the largest value in the rolling window."""
        return max(self.deque)

    @property
    def value(self):
        """Return the most recently recorded value."""
        return self.deque[-1]

    def __str__(self):
        """Format the current window and global statistics."""
        return self.fmt.format(
            median = self.median,
            avg = self.avg,
            global_avg = self.global_avg,
            max = self.max,
            value = self.value)


# ----------------------------------------------------------------------- #
# print the configurations
def print_configs(cfg):
    """
    Print selected model settings as a table.
    Args:
    - cfg: Configuration with model.num_classes and model.backbone.
    """

    # ----------------------------------------------------------------------- #
    # Print named settings in table rows.
    def formatted_output(**kwargs):
        """Print named settings in table rows."""
        print("Configurations: ")
        print("-" * 75)
        print("|%20s | %50s|" % ("keys", "values"))
        print("-" * 75)
        for key, value in kwargs.items():
            print("|%20s | %50s|" % (str(key), str(value)))
        print("-" * 75)

    formatted_output(
        num_classes = cfg.model.num_classes,
        backbone = cfg.model.backbone,
    )
