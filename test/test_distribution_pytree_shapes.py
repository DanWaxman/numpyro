# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import jax
import jax.numpy as jnp

import numpyro.distributions as dist
from numpyro.distributions.batch_util import vmap_over
from numpyro.distributions.transforms import (
    AffineTransform,
    CatTransform,
    ExpTransform,
    IndependentTransform,
    SimplexToOrderedTransform,
)


def normal(x):
    return dist.Normal(x, jnp.ones_like(x))


CASES = [
    (normal, (2,), ()),
    (lambda x: dist.HalfNormal(jnp.exp(x)), (2,), ()),
    (lambda x: dist.LogNormal(x, 1), (2,), ()),
    (lambda x: dist.MultivariateNormal(x, scale_tril=jnp.eye(2)), (), (2,)),
    (
        lambda x: dist.MatrixNormal(
            x[:, None] + jnp.zeros((2, 3)), jnp.eye(2), jnp.eye(3)
        ),
        (),
        (2, 3),
    ),
    (lambda x: dist.Dirichlet(jnp.exp(x)), (), (2,)),
    (lambda x: dist.Categorical(probs=jax.nn.softmax(x)), (), ()),
    (lambda x: dist.Delta(x, event_dim=1), (), (2,)),
    (lambda x: dist.Unit(x), (2,), (0,)),
    (lambda x: normal(x).to_event(1), (), (2,)),
    (
        lambda x: dist.MultivariateNormal(
            jnp.broadcast_to(x, (4, 2)), scale_tril=jnp.eye(2)
        ).to_event(1),
        (),
        (4, 2),
    ),
    (lambda x: normal(x).expand((4, 2)), (4, 2), ()),
    (lambda x: normal(x[None]).expand((4, 2)), (4, 2), ()),
    (lambda x: normal(x).expand((4, 2)).to_event(1), (4,), (2,)),
    (lambda x: normal(x).mask(False), (2,), ()),
    (lambda x: normal(x).mask(jnp.ones_like(x, dtype=bool)), (2,), ()),
    (lambda x: dist.TruncatedNormal(x, 1, low=-1), (2,), ()),
    (
        lambda x: dist.MixtureSameFamily(
            dist.Categorical(probs=jnp.ones(2) / 2), normal(x)
        ),
        (),
        (),
    ),
    (
        lambda x: dist.MixtureGeneral(
            dist.Categorical(probs=jnp.ones(2) / 2), [normal(x), dist.Laplace(x, 1)]
        ),
        (2,),
        (),
    ),
    (lambda x: dist.GaussianRandomWalk(jnp.exp(x), num_steps=4), (2,), (4,)),
    (
        lambda x: dist.TransformedDistribution(
            normal(x).to_event(1),
            IndependentTransform(AffineTransform(0, 2), 1),
        ),
        (),
        (2,),
    ),
    (
        lambda x: dist.TransformedDistribution(
            dist.Dirichlet(jnp.exp(x[:, None] + jnp.zeros(4))),
            SimplexToOrderedTransform(0),
        ),
        (2,),
        (3,),
    ),
    (
        lambda x: dist.TransformedDistribution(
            normal(x).to_event(1),
            CatTransform([AffineTransform(0, 2), AffineTransform(1, 3)], dim=-1),
        ),
        (),
        (2,),
    ),
]


@pytest.mark.parametrize("factory,batch,event", CASES)
@pytest.mark.parametrize("mapping", ["vmap", "nested", "scan"])
def test_mapped_distribution_shape_contract(factory, batch, event, mapping):
    x = jnp.zeros((3, 2))
    if mapping == "nested":
        d = jax.jit(jax.vmap(jax.vmap(factory)))(jnp.zeros((5, 3, 2)))
        prefix = (5, 3)
    elif mapping == "scan":
        _, d = jax.lax.scan(lambda _, x: (None, factory(x)), None, x)
        prefix = (3,)
    else:
        d = jax.jit(jax.vmap(factory))(x)
        prefix = (3,)
    assert d.batch_shape == prefix + batch
    assert d.event_shape == event
    samples = jax.jit(lambda d, key: d.sample(key, (7,)))(d, jax.random.key(0))
    assert samples.shape == (7,) + prefix + batch + event
    assert d.log_prob(samples).shape == (7,) + prefix + batch


def test_normal_samples_match_native_batch():
    x = jnp.arange(6.0).reshape((3, 2))
    d = jax.vmap(normal)(x)
    expected = normal(x)
    assert_array_equal(d.mean, expected.mean)
    assert_array_equal(d.variance, expected.variance)
    assert_array_equal(d.entropy(), expected.entropy())
    assert_array_equal(
        d.sample(jax.random.key(0), (5,)), expected.sample(jax.random.key(0), (5,))
    )
    assert_array_equal(jax.vmap(lambda d: d.mean)(expected), expected.mean)


def test_shape_changes_and_scan_carry():
    d = jax.vmap(normal)(jnp.zeros((3, 2)))
    assert "_batch_shape" not in d.gather_pytree_aux_fields()
    assert jax.tree.map(lambda x: x[0], d).batch_shape == (2,)
    final, _ = jax.lax.scan(lambda d, _: (normal(d.loc), None), d, None, length=2)
    assert final.batch_shape == (3, 2)
    abstract = jax.eval_shape(normal, jax.ShapeDtypeStruct((3, 2), jnp.float32))
    assert abstract.batch_shape == (3, 2)
    gradient = jax.jit(jax.grad(lambda d: d.log_prob(jnp.ones((3, 2))).sum()))(d)
    assert_array_equal(gradient.loc, jnp.ones((3, 2)))


def test_custom_axes_and_placeholders():
    prototype = normal(jnp.zeros(2))
    axes = vmap_over(prototype, loc=1, scale=None)
    d = jax.vmap(lambda x: dist.Normal(x, jnp.ones(2)), out_axes=axes)(
        jnp.zeros((3, 2))
    )
    assert d.loc.shape == (2, 3)
    assert d.scale.shape == (2,)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        _ = d.batch_shape
    assert jax.vmap(lambda d: d.mean, in_axes=(axes,))(d).shape == (3, 2)
    leaves, treedef = jax.tree.flatten(prototype)
    placeholders = jax.tree.unflatten(treedef, [object() for _ in leaves])
    assert jax.tree.structure(placeholders) == treedef


def test_nested_custom_axes():
    prototype = dist.MultivariateNormal(jnp.zeros(2), scale_tril=jnp.eye(2))
    scale_axes = vmap_over(prototype, loc=None, scale_tril=1)
    loc_axes = vmap_over(prototype, loc=1, scale_tril=None)
    make = jax.vmap(
        jax.vmap(
            lambda m, s: dist.MultivariateNormal(m, scale_tril=s),
            in_axes=(None, 0),
            out_axes=scale_axes,
        ),
        in_axes=(0, None),
        out_axes=loc_axes,
    )
    d = make(jnp.zeros((5, 2)), jnp.broadcast_to(jnp.eye(2), (3, 2, 2)))
    assert d.loc.shape == (2, 5)
    assert d.scale_tril.shape == (2, 3, 2)
    samples = jax.vmap(
        jax.vmap(lambda d: d.sample(jax.random.key(0)), in_axes=(scale_axes,)),
        in_axes=(loc_axes,),
    )(d)
    assert samples.shape == (5, 3, 2)


@pytest.mark.parametrize(
    "base_shape,target", [((2,), (4, 2)), ((1, 2), (4, 2)), ((1, 2), (6, 4, 2))]
)
def test_expanded_values_and_intermediates(base_shape, target):
    loc = jnp.arange(3 * np.prod(base_shape), dtype=float).reshape((3,) + base_shape)

    def factory(x):
        return dist.LogNormal(x, 1).expand(target)

    d = jax.vmap(factory)(loc)
    expected_mean = jax.vmap(lambda x: factory(x).mean)(loc)
    assert_allclose(d.mean, expected_mean)
    samples, intermediates = d.sample_with_intermediates(jax.random.key(0), (5,))
    expected_lp = jax.vmap(
        lambda x, y: factory(x).log_prob(y), in_axes=(0, 1), out_axes=1
    )(loc, samples)
    assert_allclose(d.log_prob(samples), expected_lp)
    assert_allclose(
        d.log_prob(samples, intermediates), expected_lp, rtol=1e-6, atol=1e-6
    )


def test_parameter_free_declared_shapes_roundtrip():
    d = dist.ImproperUniform(dist.constraints.real, (3,), (2,))
    copied = jax.jit(lambda: d)()
    assert copied.batch_shape == (3,)
    assert copied.event_shape == (2,)


@pytest.mark.parametrize("masked", [False, True])
def test_expanded_parameterized_support(masked):
    def factory(x):
        d = dist.Uniform(x, x + 1).expand((4, 2))
        return d.mask(jnp.ones((4, 2), dtype=bool)) if masked else d

    d = jax.vmap(factory)(jnp.zeros((3, 2)))
    samples = d.sample(jax.random.key(0), (5,))
    assert samples.shape == (5, 3, 4, 2)
    assert jnp.all(d.support(samples))
    assert_array_equal(d.log_prob(samples), jnp.zeros(samples.shape))


@pytest.mark.parametrize("transform_type", [AffineTransform, ExpTransform])
def test_transformed_parameterized_support(transform_type):
    def factory(x):
        domain = dist.constraints.interval(0, 4)
        transform = (
            transform_type(0, 2, domain=domain)
            if transform_type is AffineTransform
            else transform_type(domain=domain)
        )
        return dist.TransformedDistribution(dist.Uniform(x, x + 1), transform)

    d = jax.vmap(factory)(jnp.zeros((3, 2)))
    samples = d.sample(jax.random.key(0), (5,))
    assert samples.shape == (5, 3, 2)
    assert jnp.all(d.support(samples))
    assert jnp.all(jnp.isfinite(d.log_prob(samples)))


@pytest.mark.parametrize("same_family", [False, True])
def test_mixture_broadcast_cdf(same_family):
    def factory(x):
        components = (
            dist.Normal(x, 1)
            if same_family
            else [dist.Normal(x[0], 1), dist.Laplace(x[1], 1)]
        )
        return dist.Mixture(dist.Categorical(probs=jnp.full((4, 2), 0.5)), components)

    loc = jnp.arange(6.0).reshape((3, 2))
    d = jax.vmap(factory)(loc)
    values = jnp.zeros((5, 3, 4))
    second = dist.Normal if same_family else dist.Laplace
    expected = 0.5 * (
        dist.Normal(loc[:, :1], 1).cdf(values) + second(loc[:, 1:], 1).cdf(values)
    )
    assert_allclose(d.cdf(values), expected)
    assert_allclose(factory(loc[0]).cdf(jnp.zeros(4)), expected[0, 0])


def test_expanded_cdf_icdf():
    d = jax.vmap(lambda x: normal(x).expand((4, 2)))(jnp.zeros((3, 2)))
    q = jnp.full((5, 3, 4, 2), 0.7)
    samples = jax.jit(lambda d, q: d.icdf(q))(d, q)
    assert samples.shape == q.shape
    assert_allclose(d.cdf(samples), q, rtol=1e-6)
