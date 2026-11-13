/* Batch native MuJoCo queries without changing their order or cutoff. */
#include <mujoco/mjdata.h>
typedef double (*DistanceQuery)(const void *, const void *, int, int, double, double *);
typedef void (*PositionUpdate)(const mjModel *, mjData *);
#ifdef _WIN32
/* No runtime initialization is needed by this allocation-free wrapper. */
int _fltused = 0;
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
EXPORT int header_version(void) { return MJ_HEADER_VERSION; }

EXPORT long long geom_distances(DistanceQuery query, const void *model, const void *data,
                         const long long *pairs, long long count, double cutoff,
                         double *distances, double *witnesses) {
    long long nearest = -1;
    for (long long i = 0; i < count; ++i) {
        distances[i] = query(model, data, (int)pairs[2*i], (int)pairs[2*i+1],
                             cutoff, witnesses+6*i);
        if (nearest < 0 || distances[i] < distances[nearest]) nearest = i;
    }
    return nearest;
}

/* The same forward differences as Python, with one boundary crossing per matrix. */
EXPORT void contact_derivatives(PositionUpdate kinematics, PositionUpdate composition,
                                PositionUpdate collision, const mjModel *model, mjData *data,
                                const long long *joints, long long count, const double *values,
                                const double *steps, const long long *moving, long long rows,
                                const double *baseline, double spatial, double *result) {
    for (long long column = 0; column < count; ++column) {
        for (long long j = 0; j < count; ++j) data->qpos[joints[j]] = values[j];
        data->qpos[joints[column]] += steps[column];
        kinematics(model, data);
        composition(model, data);
        collision(model, data);
        for (long long row = 0; row < rows; ++row) result[row*count+column] = 0.;
        for (int c = 0; c < data->ncon; ++c) {
            const mjContact *contact = data->contact+c;
            if (contact->dist >= 0.) continue;
            for (int side = 0; side < 2; ++side) {
                int geom = contact->geom[side];
                if (geom < 0) continue;
                long long row = moving[geom];
                if (row >= 0 && contact->dist < result[row*count+column])
                    result[row*count+column] = contact->dist;
            }
        }
        for (long long row = 0; row < rows; ++row)
            result[row*count+column] = -(result[row*count+column]/spatial-baseline[row])/steps[column];
    }
    for (long long j = 0; j < count; ++j) data->qpos[joints[j]] = values[j];
    kinematics(model, data);
    composition(model, data);
    collision(model, data);
}
