"""Bounded, fail-closed recovery; this is not an original-objective certificate.

Every failed audit returns the exact solution for that update. Approximate
updates remain suspended until two subsequent same-state audits pass. Only the
correction cadence adapts; field updates and numerical thresholds do not.
"""
import math


class ProxyRecovery:
    def __init__(self, maximum_interval=32):
        if maximum_interval < 1:
            raise ValueError('Original-objective correction interval must be positive')
        self.maximum_interval = int(maximum_interval)
        self.minimum_interval = min(4, self.maximum_interval)
        self.interval = self.maximum_interval
        self.recovering = False
        self.next_trial = 0
        self.recovery_passes = 0
        self.low_error_passes = 0
        self.failures = 0
        self.consecutive_failures = 0
        self.recoveries = 0
        self.audits = 0

    def reason(self, iteration, last_original):
        if self.recovering:
            return 'accuracy_guard_recovery'
        if last_original is None or iteration - last_original >= self.interval:
            return 'periodic_original_correction'
        return None

    def trial_due(self, iteration):
        return not self.recovering or iteration >= self.next_trial

    def observe(self, iteration, audit):
        # Missing, nonfinite, or out-of-limit measurements never unlock reuse.
        relative = audit.get('all_node_relative_field_l2', float('inf'))
        axis = audit.get('axis_p95_degrees')
        residual = audit.get('original_projected_gradient_residual', float('inf'))
        energy = audit.get('candidate_original_energy', float('inf'))
        passed = (audit.get('passed') is True and math.isfinite(relative)
                  and relative <= .01 and math.isfinite(residual) and math.isfinite(energy)
                  and (axis is None or math.isfinite(axis) and axis <= 3.))
        self.audits += 1
        if not passed:
            self.recovering = True
            self.failures += 1
            self.consecutive_failures += 1
            self.recovery_passes = self.low_error_passes = 0
            self.interval = max(self.minimum_interval, self.interval // 2)
            # Exact updates continue during backoff; only extra trial audits
            # are throttled. No error can permanently latch the proxy off.
            self.next_trial = iteration + (4 if self.consecutive_failures >= 3 else 1)
            return 'reject_and_correct'
        self.consecutive_failures = 0
        if self.recovering:
            self.recovery_passes += 1
            self.next_trial = iteration + 1
            if self.recovery_passes >= 2:
                self.recovering = False
                self.recovery_passes = self.low_error_passes = 0
                self.recoveries += 1
                return 'resume_after_two_passes'
            return 'probation_pass'
        # Lengthen cautiously, only after four comfortably small-error audits.
        if relative <= .0025 and (axis is None or axis <= .75):
            self.low_error_passes += 1
        else:
            self.low_error_passes = 0
        if self.low_error_passes >= 4:
            self.interval = min(self.maximum_interval, self.interval * 2)
            self.low_error_passes = 0
        return 'periodic_pass'

    def snapshot(self):
        return dict(version='r13_recoverable_audit_v1',
                    mode='exact_recovery' if self.recovering else 'proxy_allowed',
                    correction_interval=self.interval, maximum_interval=self.maximum_interval,
                    minimum_interval=self.minimum_interval, next_trial_iteration=self.next_trial,
                    required_recovery_passes=2, recovery_passes=self.recovery_passes,
                    failures=self.failures, consecutive_failures=self.consecutive_failures,
                    recoveries=self.recoveries, audits=self.audits,
                    field_update_interval=1, thresholds_relaxed=False)
