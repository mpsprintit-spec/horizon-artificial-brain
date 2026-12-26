//go:build horizon_native_credit_integration && horizon_discovery_explicit_control

package knowledge

// Only the separate explicit-teaching build may allocate one extra query.
// The discovery and retention runs use the bcbfad6 ceiling of 34.
const nDiagnosisQueryLimit = 35
