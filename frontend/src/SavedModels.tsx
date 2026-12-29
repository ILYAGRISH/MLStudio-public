import type { Model, Studio } from './api'
import ExperimentJournal from './ExperimentJournal'
import ExperimentRecord from './ExperimentRecord'
import { parseModelsRoute } from './ExperimentShared'

type SavedModelsProps = { studio: Studio; predict: (m: Model) => void; route: string }

export default function SavedModels({ studio, predict, route }: SavedModelsProps) {
  const parsed = parseModelsRoute(route)
  if (parsed.kind === 'detail') {
    return (
      <ExperimentRecord
        studio={studio}
        predict={predict}
        route={route}
        source={parsed.source}
        id={parsed.id}
      />
    )
  }
  return (
    <ExperimentJournal
      key={route}
      studio={studio}
      predict={predict}
      route={route}
      view={parsed.view}
      params={parsed.params}
    />
  )
}
