//go:build horizon_native_credit_integration && !horizon_discovery_explicit_control

package knowledge

// The verified experimental parent holds 30 numeric queries. Four utility
// estimates fit under this bounded experimental ceiling alongside those queries.
const nDiagnosisQueryLimit = 34
