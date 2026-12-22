"""Discrete DBSCAN: points with identical coordinates are stored once, with a count."""

# Discrete DBSCAN, from the ddbscan package (https://pypi.org/project/ddbscan/)
# by Allan Inocencio de Souza Costa, MIT License:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions: The above copyright notice and this
# permission notice shall be included in all copies or substantial portions of the
# Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

from dataclasses import dataclass, field

from scipy.spatial import cKDTree


@dataclass
class PointData:
    """One distinct coordinate.

    count: points at this coordinate. cluster: label, -1 for noise.
    neighbourhood: indices of coordinates within eps, including itself.
    size_neighbourhood: points (not coordinates) within eps. desc: latest description.
    """

    count: int
    desc: str = ""
    cluster: int = -1
    neighbourhood: list = field(default_factory=list)
    size_neighbourhood: int = 0

    def __post_init__(self):
        self.size_neighbourhood = self.count  # it contains itself


class DDBSCAN:
    """DBSCAN over distinct coordinates, which can be added one at a time.

    eps: neighbourhood radius. min_pts: points needed within eps to be a core point.
    """

    def __init__(self, eps, min_pts):
        self.eps = eps
        self.min_pts = min_pts
        self.points = []
        self.points_data = []
        self.clusters = []
        self.tree = None
        self._index = {}

    def add_point(self, point, count=1, desc="", compute_increment=False):
        """Add `count` points at `point`. With compute_increment, `count` is the new total."""
        key = tuple(point)
        index = self._index.get(key)
        if index is not None:
            data = self.points_data[index]
            if compute_increment:
                count -= data.count
                if count < 0:
                    raise ValueError("Error computing increment: negative value found.")
            data.count += count
            data.desc = desc
            for neighbour in data.neighbourhood:
                self.points_data[neighbour].size_neighbourhood += count
            return

        index = self._index[key] = len(self.points)
        self.points.append(list(point))
        data = PointData(count, desc)
        self.points_data.append(data)
        self.tree = cKDTree(self.points)
        data.neighbourhood = self.tree.query_ball_point(point, self.eps)
        for neighbour in data.neighbourhood:
            if neighbour != index:
                other = self.points_data[neighbour]
                data.size_neighbourhood += other.count
                other.neighbourhood.append(index)
                other.size_neighbourhood += count

    def set_params(self, eps, min_pts):
        """Change the parameters and rebuild the neighbourhoods."""
        self.eps = eps
        self.min_pts = min_pts
        for point, data in zip(self.points, self.points_data, strict=True):
            data.cluster = -1
            data.neighbourhood = self.tree.query_ball_point(point, eps)
        for data in self.points_data:
            data.size_neighbourhood = sum(self.points_data[i].count for i in data.neighbourhood)

    def compute(self):
        """Label every coordinate with a cluster number, or -1 for noise."""
        self.clusters = []
        for data in self.points_data:
            data.cluster = -1
        visited = set()
        for i, data in enumerate(self.points_data):
            if i in visited:
                continue
            visited.add(i)
            if data.size_neighbourhood < self.min_pts:
                continue
            label = len(self.clusters)
            data.cluster = label
            members = {i}
            self.clusters.append(members)
            pending = set(data.neighbourhood)
            while pending:
                j = pending.pop()
                other = self.points_data[j]
                if j not in visited:
                    visited.add(j)
                    if other.size_neighbourhood >= self.min_pts:
                        pending |= set(other.neighbourhood)
                # Also claims points that were first set aside as noise.
                if other.cluster == -1:
                    other.cluster = label
                    members.add(j)
