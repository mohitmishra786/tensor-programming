/* Runs on the computer that builds the program for the board. */
#ifndef CHB_TRAINED_H
#define CHB_TRAINED_H

#include "../chC/net.h"
#include "small.h"

enum { POINTS = 300 };

/* Trains the network of appendix C, with the same start and steps. */
net trained_net(void);
/* The 300 points that were not used for training */
void new_points(tn_tensor *x, int *label);

/* x from 2^-32 to just below 2^29, so that the shift is 1 to 62 */
factor factor_from(double x);
int16_t to_q11(double x);
void small_from(small_net *s, const net *n);

#endif
