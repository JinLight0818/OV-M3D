"""Axis-aligned ByteTrack adapted from Ultralytics v8.3.228.

Copyright Ultralytics and contributors. Licensed under AGPL-3.0, see LICENSE.
Source: https://github.com/ultralytics/ultralytics/tree/v8.3.228/ultralytics/trackers
Adapted for NumPy detections, per-tracker IDs, and NumPy-only matching and filtering.
"""

from dataclasses import dataclass

import numpy as np

_MOTION = np.eye(8)
_MOTION[:4, 4:] = np.eye(4)


def _measurement(box):
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    height = y2 - y1
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / height, height])


@dataclass
class _Track:
    track_id: int
    score: float
    label: int
    start_frame: int
    frame: int
    confirmed: bool
    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def start(cls, track_id, row, frame):
        measurement = _measurement(row[:4])
        height = measurement[3]
        position = height / 10
        velocity = 10 * height / 160
        deviations = [position, position, 1e-2, position, velocity, velocity, 1e-5, velocity]
        return cls(
            track_id, float(row[4]), int(row[5]), frame, frame, frame == 1,
            np.r_[measurement, np.zeros(4)], np.diag(np.square(deviations)),
        )

    @property
    def box(self):
        x, y, aspect, height = self.mean[:4]
        width = aspect * height
        return x - width / 2, y - height / 2, x + width / 2, y + height / 2

    def predict(self, lost):
        position = self.mean[3] / 20
        velocity = self.mean[3] / 160
        deviations = [position, position, 1e-2, position, velocity, velocity, 1e-5, velocity]
        if lost:
            self.mean[7] = 0
        self.mean = _MOTION @ self.mean
        self.covariance = _MOTION @ self.covariance @ _MOTION.T + np.diag(np.square(deviations))

    def update(self, row, frame):
        position = self.mean[3] / 20
        observed = self.covariance[:4, :4] + np.diag(np.square([position, position, 1e-1, position]))
        cross_covariance = self.covariance[:, :4]
        gain = np.linalg.solve(observed, cross_covariance.T).T
        self.mean += gain @ (_measurement(row[:4]) - self.mean[:4])
        self.covariance -= gain @ observed @ gain.T
        self.score = float(row[4])
        self.label = int(row[5])
        self.frame = frame
        self.confirmed = True


def _iou(tracks, boxes):
    first = np.asarray([track.box for track in tracks], dtype=np.float32).reshape(-1, 4)
    second = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    first_area = (first[:, 2:] - first[:, :2]).prod(axis=1)
    second_area = (second[:, 2:] - second[:, :2]).prod(axis=1)
    return intersection / (first_area[:, None] + second_area[None, :] - intersection + 1e-7)


def _assignment(costs, limit):
    """Find the minimum-cost matching with an unassigned option for each row."""
    row_count, column_count = costs.shape
    if not np.any(costs <= limit):
        return [], list(range(row_count)), list(range(column_count))

    # Use the smaller side as rows and add enough dummy columns for every
    # unmatched row. Each real pair then saves (limit - cost) over no match.
    transpose = row_count > column_count
    oriented = costs.T if transpose else costs
    rows, columns = oriented.shape
    matrix = np.full((rows, columns + rows), np.inf)
    matrix[:, :columns] = oriented
    matrix[np.arange(rows), columns + np.arange(rows)] = limit

    # Shortest augmenting paths for the rectangular Hungarian algorithm.
    # Column zero is the temporary start of each search.
    total_columns = columns + rows
    row_potential = np.zeros(rows + 1)
    column_potential = np.zeros(total_columns + 1)
    assigned_row = np.zeros(total_columns + 1, dtype=int)
    previous = np.zeros(total_columns + 1, dtype=int)
    for row in range(1, rows + 1):
        assigned_row[0] = row
        column = 0
        minimum = np.full(total_columns + 1, np.inf)
        visited = np.zeros(total_columns + 1, dtype=bool)
        while True:
            visited[column] = True
            current = assigned_row[column]
            free_columns = np.flatnonzero(~visited)
            reduced = matrix[current - 1, free_columns - 1] - row_potential[current] - column_potential[free_columns]
            better = reduced < minimum[free_columns]
            improved = free_columns[better]
            minimum[improved] = reduced[better]
            previous[improved] = column
            nearest = free_columns[np.argmin(minimum[free_columns])]
            delta = minimum[nearest]
            row_potential[assigned_row[visited]] += delta
            column_potential[visited] -= delta
            minimum[free_columns] -= delta
            column = nearest
            if assigned_row[column] == 0:
                break
        while column:
            parent = previous[column]
            assigned_row[column] = assigned_row[parent]
            column = parent

    pairs = []
    for column, row in enumerate(assigned_row[1:columns + 1]):
        if row:
            pairs.append((column, row - 1) if transpose else (row - 1, column))
    pairs.sort()
    matched_rows = {row for row, _ in pairs}
    matched_columns = {column for _, column in pairs}
    return (
        pairs,
        [row for row in range(row_count) if row not in matched_rows],
        [column for column in range(column_count) if column not in matched_columns],
    )


def _associate(tracks, detections, limit, *, fuse_score=True):
    similarity = _iou(tracks, detections[:, :4])
    if fuse_score:
        similarity *= detections[None, :, 4]
    return _assignment(1 - similarity, limit)


class ByteTrack:
    """Associate high-confidence detections first and recover tracks using weaker detections."""

    def __init__(self, max_age_frames=30, max_predict_frames=6):
        self.max_age_frames = max(1, int(max_age_frames))
        self.max_predict_frames = max(1, int(max_predict_frames))
        self.reset()

    def reset(self):
        self._active = []
        self._lost = []
        self._frame = 0
        self._next_id = 1

    @property
    def has_confirmed_tracks(self):
        return any(track.confirmed for track in self._active)

    def predict(self, frame_width=None, frame_height=None, max_predict_frames=None):
        """Advance the constant-velocity tracker without running a detector.

        Returns active confirmed tracks as
        ``(x1, y1, x2, y2, track_id, score, label, age_frames)``. Tracks older
        than the prediction limit or outside the frame are dropped.
        """
        limit = self.max_predict_frames if max_predict_frames is None else int(max_predict_frames)
        limit = max(1, limit)
        self._frame += 1
        for track in self._active:
            track.predict(lost=False)
        for track in self._lost:
            track.predict(lost=True)

        def usable(track):
            if self._frame - track.frame > limit:
                return False
            if frame_width is not None and frame_height is not None:
                x1, y1, x2, y2 = track.box
                if x1 < 0 or y1 < 0 or x2 > float(frame_width) or y2 > float(frame_height):
                    return False
            return True

        self._active = [track for track in self._active if usable(track)]
        self._lost = [
            track for track in self._lost
            if usable(track) and 0 < self._frame - track.frame <= self.max_age_frames
        ]
        self._remove_duplicates()
        return [
            (*track.box, track.track_id, track.score, track.label,
             self._frame - track.frame)
            for track in self._active if track.confirmed
        ]

    def update(self, detections):
        """Consume an array of (x1, y1, x2, y2, confidence, class) detections."""
        self._frame += 1
        scores = detections[:, 4]
        confident = scores >= 0.25
        high = detections[confident]
        low = detections[(scores > 0.1) & ~confident]
        active = [track for track in self._active if track.confirmed]
        pending = [track for track in self._active if not track.confirmed]
        pool = active + self._lost
        for index, track in enumerate(pool):
            track.predict(lost=index >= len(active))

        matches, unmatched, unused = _associate(pool, high, 0.8)
        recovered = []
        for track_idx, detection_idx in matches:
            track = pool[track_idx]
            track.update(high[detection_idx], self._frame)
            if track_idx >= len(active):
                recovered.append(track)

        remaining = [pool[index] for index in unmatched if index < len(active)]
        matches, unmatched, _ = _associate(remaining, low, 0.5, fuse_score=False)
        for track_idx, detection_idx in matches:
            remaining[track_idx].update(low[detection_idx], self._frame)
        newly_lost = [remaining[index] for index in unmatched]

        high = high[unused]
        matches, _, unused = _associate(pending, high, 0.7)
        for track_idx, detection_idx in matches:
            pending[track_idx].update(high[detection_idx], self._frame)

        self._active = [track for track in self._active if track.frame == self._frame]
        for index in unused:
            self._active.append(_Track.start(self._next_id, high[index], self._frame))
            self._next_id += 1
        self._active.extend(recovered)
        self._lost = [
            track for track in self._lost + newly_lost
            if 0 < self._frame - track.frame <= self.max_age_frames
        ]
        self._remove_duplicates()
        return [
            (*track.box, track.track_id, track.score, track.label)
            for track in self._active if track.confirmed
        ]

    def _remove_duplicates(self):
        overlaps = _iou(self._active, [track.box for track in self._lost])
        active_duplicates = set()
        lost_duplicates = set()
        for active_index, lost_index in np.argwhere(overlaps > 0.85):
            active = self._active[active_index]
            lost = self._lost[lost_index]
            if active.frame - active.start_frame > lost.frame - lost.start_frame:
                lost_duplicates.add(lost_index)
            else:
                active_duplicates.add(active_index)
        self._active = [track for index, track in enumerate(self._active) if index not in active_duplicates]
        self._lost = [track for index, track in enumerate(self._lost) if index not in lost_duplicates]
