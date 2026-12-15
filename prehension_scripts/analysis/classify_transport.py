#!python3
# -*- coding: utf-8 -*-
"""
Cross-validated classification of transport ball weight and texture through time.

For each of the --sessions (empty -> every session with a transport_trials.csv), uses the
trials marked with label_transport and, for each alignment (first contact, lift, release,
reward), trains a k-fold cross-validated LDA on the session's causally smoothed,
square-rooted activity at every time bin, and again on a condition-matched pseudo-population
pooled across the sessions.  Each alignment uses the trials marked with that event.  Plotted
like figure_classification_time: sessions thin grey, the pooled pseudo-population thick
black, shuffle chance dashed, theoretical chance solid green.  Saves PNG, PDF and CSV into
<processed_server>/pooled_figures/classify_transport, named after the --sessions tokens.

Copyright (C) 2026 Anton Sobinov
https://github.com/SobinovLab/prehension

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import argparse

from prehension import preset
from prehension.tools import cmd_args
from prehension.analysis.classify_transport import ALIGNMENTS, classify_transport
from prehension.neural_plotting.common.pooling import CAUSAL_SIGMA
from prehension.neural_processing.common.population import MIN_RATE_HZ
from prehension.tools.transport import BALL


if __name__ == '__main__':
    _, current_preset, argv = preset.process_args_for_preset()
    parser = argparse.ArgumentParser(
        description='Classify ball weight and texture around first contact, lift, release '
                    'and reward, per session and pooled across sessions.')
    cmd_args.add_default_kwarguments(
        parser, {'server': current_preset['default_server'],
                 'processed_server': current_preset['processed_server']})
    cmd_args.add_default_arguments(parser, ('sessions', 'processes', 'drift_correct'))
    parser.add_argument('--units', nargs='+',
                        help='Unit IDs or all, good, modulated (default: all).')
    parser.add_argument('--min_rate', '--min_hz', type=float, default=MIN_RATE_HZ, metavar='HZ',
                        help='Keep units with mean rate above this threshold in each event window '
                             '(default: %(default)s Hz).')
    parser.add_argument('--causal_sigma', type=float, default=CAUSAL_SIGMA, metavar='SECONDS',
                        help='SD of the causal half-Gaussian firing-rate filter in seconds '
                             '(default: %(default)s). Use 0 to disable smoothing.')
    parser.add_argument('--avg_window', type=float, default=None, metavar='SECONDS',
                        help='Average activity over a centered moving window of this width '
                             'after causal filtering and square-root transformation. '
                             'Off by default.')
    parser.add_argument('--group', choices=tuple(BALL),
                        help='Classify only this ball property (default: both).')
    parser.add_argument('--align', nargs='+', choices=('all', *ALIGNMENTS), default=['all'],
                        help='One or more alignment points in plot order (default: all).')
    parser.add_argument('--before', type=float, default=1., help='Seconds before each event.')
    parser.add_argument('--after', type=float, default=1., help='Seconds after each event.')
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--seed', type=int, help='Random seed for stratified folds and shuffles.')
    parser.add_argument('--no_show', dest='show', action='store_false',
                        help='Save the results without opening the figure.')
    args = parser.parse_args(argv)
    print(classify_transport(args.server, args.processed_server, args.sessions, args.units,
                             args.before, args.after, args.n_folds, args.processes, args.seed,
                             min_hz=args.min_rate, group=args.group, show=args.show,
                             causal_sigma=args.causal_sigma, avg_window=args.avg_window,
                             align=args.align, drift_correct=args.drift_correct))
