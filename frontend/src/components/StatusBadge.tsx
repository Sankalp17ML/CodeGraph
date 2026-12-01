interface StatusBadgeProps {
  status: 'discovered' | 'indexing' | 'indexed' | 'error'
}

const colors: Record<string, string> = {
  discovered: 'bg-yellow-100 text-yellow-800',
  indexing: 'bg-blue-100 text-blue-800',
  indexed: 'bg-green-100 text-green-800',
  error: 'bg-red-100 text-red-800',
}

export default function StatusBadge({ status }: StatusBadgeProps) {
  return (
    <span className={`px-2 py-1 rounded-full text-xs font-medium ${colors[status]}`}>
      {status.charAt(0).toUpperCase() + status.slice(1)}
    </span>
  )
}
