import { createContext, useContext } from 'react'

/** The signed-in user and their likes. */
export const Session = createContext(null)
export const useSession = () => useContext(Session)
