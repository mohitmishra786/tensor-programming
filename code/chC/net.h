/* A network with two layers that learns to put points into classes.
 *
 *     z = x * transpose(w1) + b1       points x hidden
 *     h = silu(z)
 *     p = softmax(h * transpose(w2) + b2)   points x classes
 */
#ifndef CHC_NET_H
#define CHC_NET_H

#include "tensor.h"

// ANCHOR: net
/* The weights. A gradient has one number for each weight, so it has
   this type too. */
typedef struct {
    tn_tensor w1, b1; /* hidden x in, 1 x hidden */
    tn_tensor w2, b2; /* classes x hidden, 1 x classes */
} net;

/* What the forward pass leaves for the backward pass */
typedef struct {
    tn_tensor h, slope; /* points x hidden: silu(z), and its slope */
    tn_tensor p;        /* points x classes */
    tn_tensor e1, e2;   /* the gradients for z and for the logits */
} trace;
// ANCHOR_END: net

/* All weights 0 */
net net_create(size_t in, size_t hidden, size_t classes);
void net_free(net *n);
/* Random weights that keep the size of the numbers about the same */
void net_start(net *n, uint64_t seed);
/* n += factor * g */
void net_add(net *n, float factor, const net *g);
/* n *= factor */
void net_scale(net *n, float factor);

trace trace_create(const net *n, size_t points);
void trace_free(trace *t);

/* Returns the mean loss of the points, and fills in the trace. */
double forward(const net *n, const tn_tensor *x, const int *label,
               trace *t);
/* The gradient of this loss. Call forward first. */
void backward(const net *n, const tn_tensor *x, const int *label,
              trace *t, net *gradient);

/* The share of points whose largest probability is the right one */
double accuracy(const trace *t, const int *label);

/* points on arms that turn around the centre, one arm for each class */
void spiral(tn_tensor *x, int *label, size_t classes, uint64_t seed);

/* The same loss in double precision, from the formulas. */
double plain_loss(const net *n, const tn_tensor *x, const int *label);

#endif
