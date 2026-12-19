"""Shared coordinate-to-logits Gaussian field queries."""
import torch
from torch import nn



def decode_covered_logits(decoder, points, features, point_indices, num_classes):
    covered = point_indices.unique().long()  # index_copy requires int64 indices.
    decoded = (
        decoder(points[covered], features[covered])
        if covered.numel()
        else features.new_empty((0, num_classes))
    )
    logits = decoded.new_full((points.shape[0], num_classes), -1e4)
    logits[:, 0] = 0

    return logits.index_copy(0, covered, decoded)


class GaussianNeuralField(nn.Module):
    """Gaussian geometry and latent features are decoded into semantic logits."""

    def _field_tensors(self, gs_of_field):

        return (gs_of_field["means"], gs_of_field["scales"],
                gs_of_field["quaternions"], gs_of_field["features"])


    def decode_gaussian_semantics(self, gs_of_field):
        means, _, _, features = self._field_tensors(gs_of_field)

        return self.decode_semantics(means, features)


    def decode_semantics(self, coordinates, features):

        return self.point_decoder(coordinates, features)


    def _validate_coordinates(self, coordinates, batch_size):
        if len(coordinates) != batch_size:
            raise ValueError("coordinates must contain one tensor per gs_of_field sample")

        if any(points.ndim != 2 or points.shape[-1] != 3 for points in coordinates):
            raise ValueError("Each coordinate tensor must have shape [N,3]")


    def aggregate_semantics(self, coordinates, *, gs_of_field):
        means, scales, quaternions, features = self._field_tensors(gs_of_field)
        self._validate_coordinates(coordinates, means.shape[0])

        return [
            self.aggregation.semantic(points, means[index], scales[index],
                                      quaternions[index], features[index])
            for index, points in enumerate(coordinates)
        ]


    def aggregate_density(self, coordinates, *, gs_of_field):
        means, scales, quaternions, _ = self._field_tensors(gs_of_field)
        self._validate_coordinates(coordinates, means.shape[0])

        return [
            self.aggregation.density(points, means[index], scales[index], quaternions[index])
            for index, points in enumerate(coordinates)
        ]


    def query_gnfield(self, coordinates, *, gs_of_field):
        """Evaluate the Gaussian neural field at scene coordinates."""
        aggregations = self.aggregate_semantics(
            coordinates,
            gs_of_field=gs_of_field,
        )
        densities = [result.densities for result in aggregations]
        logits = [
            decode_covered_logits(
                self.decode_semantics,
                points,
                result.features,
                result.point_indices,
                self.num_classes,
            )
            for points, result in zip(coordinates, aggregations)
        ]

        return densities, logits
