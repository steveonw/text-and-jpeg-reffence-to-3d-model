"""Separate held-out decision gates for the NS.28 experiment. Never authorizes edits."""
from negative_space_ns28 import compare_metrics

def screen(source, comparator, candidate, source_gates, comparator_gates):
    a=compare_metrics(source,candidate)
    b=compare_metrics(comparator,candidate)
    def min_gate(v,t):return v is not None and v>=t
    def max_gate(v,t):return v is not None and v<=t
    s={
      'rgb_gain':min_gate(a['rgb']['gain'],source_gates['minimum_rgb_gain']),
      'line_gain':min_gate(a['line']['gain'],source_gates['minimum_line_gain']),
      'rgb_view':max_gate(a['rgb']['worst_view_regression'],source_gates['max_rgb_view_regression']),
      'line_view':max_gate(a['line']['worst_view_regression'],source_gates['max_line_view_regression']),
      'quiet_view':max_gate(a['quiet']['worst_view_regression'],source_gates['max_quiet_view_regression'])}
    c={
      'line_gain':min_gate(b['line']['gain'],comparator_gates['minimum_line_gain']),
      'rgb_aggregate':max_gate(b['rgb']['delta'],comparator_gates['max_rgb_aggregate_regression']),
      'rgb_view':max_gate(b['rgb']['worst_view_regression'],comparator_gates['max_rgb_view_regression']),
      'line_view':max_gate(b['line']['worst_view_regression'],comparator_gates['max_line_view_regression']),
      'quiet_view':max_gate(b['quiet']['worst_view_regression'],comparator_gates['max_quiet_view_regression'])}
    return {'vs_source':a,'vs_comparator':b,'source_gates':s,'comparator_gates':c,
            'passes_source':all(s.values()),'passes_comparator':all(c.values()),'passes_both':all(s.values()) and all(c.values()),'authorized':False}
